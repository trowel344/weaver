// GEMV kernels for the engine's VRAM-resident path.
//
// A decode step is one GEMV per projection, so this is where the time goes and
// where VRAM placement pays: the weights stay on the device and never cross the
// bus again. Activations are small (hundreds of floats), so they are copied per
// call and the device-side scratch buffers are reused.
//
// Layout: **four output rows per warp** on the aligned path (`wg_gemv_q4_rows4`),
// eight warps per block, so a block covers 32 rows. History: the first version
// used one 256-thread block per row with a shared-memory tree reduction (~60 GB/s
// on a 260 GB/s card); the second gave a warp one row, which removed the 8
// `__syncthreads` per row and the reduction became a 5-step shuffle — but it
// re-read the whole activation once per row, so at cols 2048 every KiB of weights
// dragged 8 KiB through L1, and each lane had one accumulator updated eight times
// in a row. Four rows per warp uses one activation load for four rows and sixteen
// independent chains. `wg_gemv_q4_vec32` stays for row counts not divisible by
// four.
//
// Precision: weights are stored bf16 (top 16 bits of the f32, so conversion is a
// shift) and accumulated in f32. bf16 halves the bytes each token must stream,
// which is the whole cost at batch 1, and it is the same format the reference
// implementations use. The f32 path stays for parity checks (WEAVER_GPU_F32=1).
//
// Built by crates/weaver-engine/build.rs; no crates, no cudarc.

#include <mutex>
#include <vector>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// sm_75 (Turing: RTX 20 / GTX 16 / T4) lacks `cp.async`, the k16 half-precision
// and k32 int8 `mma` shapes, and TF32. On that pass the helpers below fall back:
// synchronous copies, two k8 `mma`s per k16, and the int8 and TF32 kernels are
// never launched (the host picks the fp16 GEMM and the recurrent scan).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define WG_SM75 1
#else
#define WG_SM75 0
#endif

// The card's compute capability as major * 10 + minor, set by `wg_init`.
static int g_sm = 0;
// Shared memory one block may opt in to on that card, set by `wg_init`.
static size_t g_smem_optin = 0;
// The card `wg_init` chose, or -1 before it ran.
static int g_dev = -1;

// --- allocation failures must not poison later error checks ---------------------
//
// A failed cudaMalloc is not sticky, but it stays pending in the runtime's
// last-error slot until someone reads it. Every allocation in this file handles
// its own failure (it falls back, or the caller does), and then the next
// `cudaGetLastError() == cudaSuccess` check -- in a sync, or after a launch --
// reports that old "out of memory" as its own failure. That made a successful
// sync look failed: decoding past the planned context failed to grow the KV
// mirror (handled), then the GatedDeltaNet state readback "failed" and the
// process panicked instead of degrading.
//
// So each allocation clears exactly the error it caused: only when that error is
// still the one pending, so an unrelated launch error is never swallowed. These
// wrappers are defined before the macros below and call the real functions.
static inline cudaError_t wg_clear_if(cudaError_t rc) {
    if (rc != cudaSuccess && cudaPeekAtLastError() == rc) (void)cudaGetLastError();
    return rc;
}
static inline cudaError_t wg_try_malloc(void **p, size_t bytes) {
    return wg_clear_if(cudaMalloc(p, bytes));
}
static inline cudaError_t wg_try_host_alloc(void **p, size_t bytes, unsigned int flags) {
    return wg_clear_if(cudaHostAlloc(p, bytes, flags));
}
static inline cudaError_t wg_try_malloc_host(void **p, size_t bytes) {
    return wg_clear_if(cudaMallocHost(p, bytes));
}
#define cudaMalloc(p, b) wg_try_malloc((void **)(p), (b))
#define cudaHostAlloc(p, b, f) wg_try_host_alloc((void **)(p), (b), (f))
#define cudaMallocHost(p, b) wg_try_malloc_host((void **)(p), (b))

#define WG_ROWS_PER_BLOCK 8
#define WG_WARP 32

// Two streams, because the pager's reader threads copy expert blobs into VRAM
// while the decode thread runs GEMVs. On one stream every `wg_gemv` call's
// `cudaStreamSynchronize` also waited for the readers' 2.4 MB copies, which
// measured as ~120 us of "compute" per expert instead of ~40.
//
// Declared at file scope, above their first use: `wg_copy_in` (device-buffer
// section) needs them, and it comes before the host-side section.
static cudaStream_t g_stream = NULL;  // activations in -> GEMV -> result out
static cudaStream_t g_copy = NULL;    // expert blob -> VRAM slot

// Created once, under a lock: reader threads can make the first CUDA call, and
// two threads racing an unguarded lazy init each created a stream and one of
// them copied on a stream the other had overwritten.
static int wg_streams_init(void) {
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
    if (cudaStreamCreateWithFlags(&g_copy, cudaStreamNonBlocking) != cudaSuccess) return -1;
    return 0;
}

static int wg_streams(void) {
    static std::once_flag once;
    static int rc = -1;
    std::call_once(once, [] { rc = wg_streams_init(); });
    return rc;
}

extern "C" {

// Put the calling thread on the card `wg_init` chose. The current device is
// per thread: a helper thread that never set it talks to card 0, which with
// `--device 1` opens a second context there and routes its copies the long way.
void wg_bind_thread(void) {
    if (g_dev >= 0) cudaSetDevice(g_dev);
}

// Whether the card has sm_80's tensor-core shapes (int8 k32, TF32, cp.async).
int wg_has_sm80(void) { return g_sm >= 80; }

int wg_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}


// Card `i`: its name, compute capability, memory, and free memory. Free memory
// needs a context on the card, so it is measured only on a card this process
// is not using yet, and that context is released again (`cudaDeviceReset` on
// the active card would free every buffer the engine holds). -1 when unknown.
int wg_device_info(int i, char *name, int name_len, int *major, int *minor, long long *total,
                   long long *free_bytes) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    snprintf(name, (size_t)name_len, "%s", p.name);
    *major = p.major;
    *minor = p.minor;
    *total = (long long)p.totalGlobalMem;
    *free_bytes = -1;
    if (i == g_dev) {
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) *free_bytes = (long long)f;
        return 0;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    if (cudaSetDevice(i) == cudaSuccess) {
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) *free_bytes = (long long)f;
        cudaDeviceReset();
    }
    cudaGetLastError();
    if (g_dev >= 0) cudaSetDevice(g_dev);
    else cudaSetDevice(prev);
    return 0;
}

/* What `weaver doctor` reports: driver and runtime versions, and device 0's
 * name, compute capability and memory. Returns the device count, or -1 with
 * the CUDA error's text in `name` when the runtime cannot reach a device (no
 * driver, a driver older than the runtime, no device). */
int wg_probe(char *name, int name_len, int *major, int *minor, int *driver, int *runtime,
             long long *total_bytes) {
    *driver = 0;
    *runtime = 0;
    *major = 0;
    *minor = 0;
    *total_bytes = 0;
    cudaDriverGetVersion(driver);
    cudaRuntimeGetVersion(runtime);
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) {
        snprintf(name, name_len, "%s", cudaGetErrorString(e));
        cudaGetLastError();
        return -1;
    }
    if (n == 0) {
        snprintf(name, name_len, "no CUDA device");
        return 0;
    }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess) {
        snprintf(name, name_len, "%s", cudaGetErrorString(e));
        cudaGetLastError();
        return -1;
    }
    snprintf(name, name_len, "%s", prop.name);
    *major = prop.major;
    *minor = prop.minor;
    *total_bytes = (long long)prop.totalGlobalMem;
    return n;
}

int wg_init(int device) {
    int n = 0;
    cudaError_t ce = cudaGetDeviceCount(&n);
    if (ce != cudaSuccess || n == 0) {
        // No device is the CPU build's normal case on a machine without a
        // card; anything else (a driver older than the runtime, a broken
        // install) would otherwise fall back to the CPU without a word.
        if (ce != cudaSuccess && ce != cudaErrorNoDevice) {
            fprintf(stderr, "weaver: the GPU is not usable (%s); using the CPU. `weaver doctor` has details.\n",
                    cudaGetErrorString(ce));
        }
        cudaGetLastError();
        return -1;
    }
    if (device >= n) device = 0;
    // The kernels need sm_75 (tensor-core `mma` at k8, `ldmatrix`); sm_80 and
    // newer get `cp.async`, k16/k32 `mma` and TF32. An older card would fail at
    // its first launch; refusing it here sends the engine to the CPU path.
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return -1;
    if (prop.major * 10 + prop.minor < 75) {
        fprintf(stderr, "weaver: %s is sm_%d%d; the GPU path needs sm_75 or newer, using the CPU\n",
                prop.name, prop.major, prop.minor);
        return -1;
    }
    g_sm = prop.major * 10 + prop.minor;
    g_smem_optin = prop.sharedMemPerBlockOptin;
    const cudaError_t set = cudaSetDevice(device);
    if (set == cudaSuccess) g_dev = device;
    return (int)set;
}

int wg_mem_info(long long *free_bytes, long long *total_bytes) {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -1;
    *free_bytes = (long long)f;
    *total_bytes = (long long)t;
    return 0;
}

void *wg_upload(const void *host, size_t bytes) {
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    if (cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        return NULL;
    }
    return p;
}

/// `n` bf16 values from a host array of the same length.
void *wg_upload_bf16(const uint16_t *host, size_t n) {
    return wg_upload(host, n * sizeof(uint16_t));
}

void wg_release(void *p) {
    if (p) cudaFree(p);
}

__device__ __forceinline__ float wg_warp_reduce(float v) {
#pragma unroll
    for (int off = WG_WARP / 2; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// bf16 -> f32 is a shift: the value is the top half of the f32 bit pattern.
__device__ __forceinline__ float wg_half_lo(unsigned int packed) {
    return __uint_as_float(packed << 16);
}
__device__ __forceinline__ float wg_half_hi(unsigned int packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

// --- f32 weights -----------------------------------------------------------

__global__ __launch_bounds__(256) void wg_gemv_vec4(const float4 *__restrict__ w,
                                                    const float4 *__restrict__ x,
                                                    float *__restrict__ out, int rows,
                                                    int cols4) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const float4 *wr = w + (long)row * cols4;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < cols4; i += WG_WARP) {
            float4 wv = wr[i];
            float4 xv = x[i];
            a.x += wv.x * xv.x;
            a.y += wv.y * xv.y;
            a.z += wv.z * xv.z;
            a.w += wv.w * xv.w;
        }
        float acc = wg_warp_reduce((a.x + a.y) + (a.z + a.w));
        if (lane == 0) out[row] = acc;
    }
}

__global__ __launch_bounds__(256) void wg_gemv_scalar(const float *__restrict__ w,
                                                      const float *__restrict__ x,
                                                      float *__restrict__ out, int rows,
                                                      int cols) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const float *wr = w + (long)row * cols;
        float acc = 0.0f;
        for (int i = lane; i < cols; i += WG_WARP) acc += wr[i] * x[i];
        acc = wg_warp_reduce(acc);
        if (lane == 0) out[row] = acc;
    }
}

// --- bf16 weights ----------------------------------------------------------
//
// 8 bf16 per 16-byte load, so a lane consumes 8 weights and 8 activations per
// iteration; the activations come as two float4s, hence `2*i` below.

__global__ __launch_bounds__(256) void wg_gemv_bf16_vec8(const uint4 *__restrict__ w,
                                                         const float4 *__restrict__ x,
                                                         float *__restrict__ out, int rows,
                                                         int cols8) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const uint4 *wr = w + (long)row * cols8;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < cols8; i += WG_WARP) {
            uint4 wv = wr[i];
            float4 xa = x[2 * i];
            float4 xb = x[2 * i + 1];
            a.x += wg_half_lo(wv.x) * xa.x;
            a.y += wg_half_hi(wv.x) * xa.y;
            a.z += wg_half_lo(wv.y) * xa.z;
            a.w += wg_half_hi(wv.y) * xa.w;
            a.x += wg_half_lo(wv.z) * xb.x;
            a.y += wg_half_hi(wv.z) * xb.y;
            a.z += wg_half_lo(wv.w) * xb.z;
            a.w += wg_half_hi(wv.w) * xb.w;
        }
        float acc = wg_warp_reduce((a.x + a.y) + (a.z + a.w));
        if (lane == 0) out[row] = acc;
    }
}

__global__ __launch_bounds__(256) void wg_gemv_bf16_scalar(const uint16_t *__restrict__ w,
                                                           const float *__restrict__ x,
                                                           float *__restrict__ out, int rows,
                                                           int cols) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const uint16_t *wr = w + (long)row * cols;
        float acc = 0.0f;
        for (int i = lane; i < cols; i += WG_WARP) {
            acc += __uint_as_float(((unsigned int)wr[i]) << 16) * x[i];
        }
        acc = wg_warp_reduce(acc);
        if (lane == 0) out[row] = acc;
    }
}

__global__ void add_bias_kernel(float *__restrict__ out, const float *__restrict__ bias, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) out[i] += bias[i];
}

// --- int4 (WVQ4) weights ---------------------------------------------------
//
// Experts are stored at 4 bits per weight, groupwise-symmetric with an f32 scale
// per 128 weights (crates/weaver-pager/src/q4.rs). A 30B-A3B expert is 4.7M
// weights = 2.4 MB at this width, which is what makes a 6 GB/s drive enough to
// decode from: at batch 1 the cost is bytes touched per token, full stop.
//
// Nibbles are two per byte, low nibble first, and are two's complement in four
// bits (`value = (nibble - 8) * scale`). One uint4 load is 32 weights, so a lane
// consumes 32 weights and 32 activations per iteration and a warp covers 1024
// columns. `group & 31 == 0` guarantees a 32-weight chunk never straddles a
// group, so the scale is loop-invariant per iteration rather than per weight.

// The nibble minus 8, as an exact float, without an int-to-float convert (a
// quarter-rate instruction on this architecture, and the bottleneck of every 4-bit
// kernel here): 0x4B000000 | n is 2^23 + n, and 2^23 + n - (2^23 + 8) = n - 8
// exactly. Same values, so every kernel's output is unchanged bit for bit.
__device__ __forceinline__ float wg_nib(unsigned int w, int k) {
    return __uint_as_float(((w >> (4 * k)) & 0xFu) | 0x4B000000u) - 8388616.0f;
}

__device__ __forceinline__ void wg_acc8(unsigned int word, const float4 xa, const float4 xb,
                                       float s, float4 &a) {
    a.x += wg_nib(word, 0) * s * xa.x;
    a.y += wg_nib(word, 1) * s * xa.y;
    a.z += wg_nib(word, 2) * s * xa.z;
    a.w += wg_nib(word, 3) * s * xa.w;
    a.x += wg_nib(word, 4) * s * xb.x;
    a.y += wg_nib(word, 5) * s * xb.y;
    a.z += wg_nib(word, 6) * s * xb.z;
    a.w += wg_nib(word, 7) * s * xb.w;
}

// --- four rows per warp: the aligned int4 path ---------------------------------
//
// 32 weights per uint4 and 32 lanes mean a lane covers one 32-column chunk, so a
// row is two chunks at cols 2048 and one at 768. Sharing that chunk across four
// rows cuts the per-lane load count from 36 to 16 per 128 weights (4 x uint4 +
// 8 x float4 + 4 x scale against 4 x 9), and the four rows give 16 independent
// FMA chains instead of 4. The arithmetic per weight and the shuffle order per
// row are unchanged, so the output is bit-identical to `wg_gemv_q4_vec32`.

#define WG_WARPS (256 / WG_WARP)
#define WG_ROWS_PER_WARP 4

__device__ __forceinline__ void wg_acc32(const uint4 &wv, const float4 *xr, float s, float4 &a) {
    wg_acc8(wv.x, xr[0], xr[1], s, a);
    wg_acc8(wv.y, xr[2], xr[3], s, a);
    wg_acc8(wv.z, xr[4], xr[5], s, a);
    wg_acc8(wv.w, xr[6], xr[7], s, a);
}

__global__ __launch_bounds__(256) void wg_gemv_q4_rows4(
    const uint4 *__restrict__ w, const float *__restrict__ scales,
    const float4 *__restrict__ x, float *__restrict__ out, int rows, int cols, int ngroups,
    int log2group) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int cols32 = cols >> 5;
    const int stride = gridDim.x * WG_WARPS * WG_ROWS_PER_WARP;
    for (int r = (blockIdx.x * WG_WARPS + wid) * WG_ROWS_PER_WARP; r < rows; r += stride) {
        const uint4 *w0 = w + (long)r * cols32;
        const uint4 *w1 = w0 + cols32;
        const uint4 *w2 = w1 + cols32;
        const uint4 *w3 = w2 + cols32;
        const float *s0 = scales + (long)r * ngroups;
        const float *s1 = s0 + ngroups;
        const float *s2 = s1 + ngroups;
        const float *s3 = s2 + ngroups;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int i = lane; i < cols32; i += WG_WARP) {
            const int g = (i << 5) >> log2group;
            const float4 *xr = x + (i << 3);
            const uint4 v0 = w0[i], v1 = w1[i], v2 = w2[i], v3 = w3[i];
            const float p0 = s0[g], p1 = s1[g], p2 = s2[g], p3 = s3[g];
            wg_acc32(v0, xr, p0, a0);
            wg_acc32(v1, xr, p1, a1);
            wg_acc32(v2, xr, p2, a2);
            wg_acc32(v3, xr, p3, a3);
        }
        const float t0 = wg_warp_reduce((a0.x + a0.y) + (a0.z + a0.w));
        const float t1 = wg_warp_reduce((a1.x + a1.y) + (a1.z + a1.w));
        const float t2 = wg_warp_reduce((a2.x + a2.y) + (a2.z + a2.w));
        const float t3 = wg_warp_reduce((a3.x + a3.y) + (a3.z + a3.w));
        if (lane == 0) {
            out[r] = t0;
            out[r + 1] = t1;
            out[r + 2] = t2;
            out[r + 3] = t3;
        }
    }
}

// --- split-K: more blocks for a short row count ------------------------------
//
// Four rows per warp covers 32 rows per block, so the 768-row gate/up of one
// expert is 24 blocks — one per SM, 8 of the 48 warps this SM can hold. The
// arithmetic is not the limit at that occupancy; latency hiding is. Splitting the
// *column* range across S blocks gives 24*S blocks and no extra weight traffic:
// each block reads a disjoint slice of every row it owns, so the bytes are the
// same and only the partial sums are new (rows x S floats, 12 KiB at 768 x 4).
//
// The reduction is a second kernel, one thread per row, adding the splits in
// ascending order: deterministic, bit-identical on every run, no atomics. It is
// *not* bit-identical to the unsplit kernel — f32 addition is not associative and
// the sums are grouped differently — which is why the checks are tolerance-based
// (`1e-4` of the magnitude) and the measured split-vs-unsplit difference is
// printed at startup rather than assumed.

__global__ __launch_bounds__(256) void wg_gemv_q4_rows4_sk(
    const uint4 *__restrict__ w, const float *__restrict__ scales,
    const float4 *__restrict__ x, float *__restrict__ part, int rows, int cols, int ngroups,
    int log2group, int splits) {
    const int s = blockIdx.y;
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int cols32 = cols >> 5;
    // Contiguous, disjoint, and covering: the split boundaries are floor divisions
    // so every chunk index belongs to exactly one block even when cols32 % splits.
    const int i0 = (int)(((long)s * cols32) / splits);
    const int i1 = (int)(((long)(s + 1) * cols32) / splits);
    const int stride = gridDim.x * WG_WARPS * WG_ROWS_PER_WARP;
    for (int r = (blockIdx.x * WG_WARPS + wid) * WG_ROWS_PER_WARP; r < rows; r += stride) {
        const uint4 *w0 = w + (long)r * cols32;
        const uint4 *w1 = w0 + cols32;
        const uint4 *w2 = w1 + cols32;
        const uint4 *w3 = w2 + cols32;
        const float *s0 = scales + (long)r * ngroups;
        const float *s1 = s0 + ngroups;
        const float *s2 = s1 + ngroups;
        const float *s3 = s2 + ngroups;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int i = i0 + lane; i < i1; i += WG_WARP) {
            const int g = (i << 5) >> log2group;
            const float4 *xr = x + (i << 3);
            wg_acc32(w0[i], xr, s0[g], a0);
            wg_acc32(w1[i], xr, s1[g], a1);
            wg_acc32(w2[i], xr, s2[g], a2);
            wg_acc32(w3[i], xr, s3[g], a3);
        }
        // The shuffle must run on every lane: narrowing to `lane == 0` here would
        // leave the other 31 outside the `__shfl_down_sync` mask.
        const float t0 = wg_warp_reduce((a0.x + a0.y) + (a0.z + a0.w));
        const float t1 = wg_warp_reduce((a1.x + a1.y) + (a1.z + a1.w));
        const float t2 = wg_warp_reduce((a2.x + a2.y) + (a2.z + a2.w));
        const float t3 = wg_warp_reduce((a3.x + a3.y) + (a3.z + a3.w));
        if (lane == 0) {
            float *p = part + (long)s * rows + r;
            p[0] = t0;
            p[1] = t1;
            p[2] = t2;
            p[3] = t3;
        }
    }
}

__global__ __launch_bounds__(256) void wg_reduce_sk(const float *__restrict__ part,
                                                    float *__restrict__ out, int rows, int splits) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float acc = part[row];
    for (int s = 1; s < splits; ++s) acc += part[(long)s * rows + row];
    out[row] = acc;
}

// --- eight rows per warp -----------------------------------------------------
//
// Same trade as four rows, one step further. Per 32-column chunk a lane loads the
// activation once (`8 x float4` = 128 B) and reuses it across eight weight rows
// instead of four, so activation traffic through L1 per weight halves. The rows
// are still independent accumulators and each row's arithmetic and shuffle order
// is untouched, so the output is bit-identical to `wg_gemv_q4_rows4` and
// `wg_gemv_q4_vec32`. `rows % 8 == 0` is not guaranteed for arbitrary shapes, so
// this is a fast path with the narrower kernels as fallbacks.

#define WG_ROWS8 8

__global__ __launch_bounds__(256) void wg_gemv_q4_rows8(
    const uint4 *__restrict__ w, const float *__restrict__ scales,
    const float4 *__restrict__ x, float *__restrict__ out, int rows, int cols, int ngroups,
    int log2group) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int cols32 = cols >> 5;
    const int stride = gridDim.x * WG_WARPS * WG_ROWS8;
    for (int r = (blockIdx.x * WG_WARPS + wid) * WG_ROWS8; r < rows; r += stride) {
        const uint4 *w0 = w + (long)r * cols32;
        const uint4 *w1 = w0 + cols32;
        const uint4 *w2 = w1 + cols32;
        const uint4 *w3 = w2 + cols32;
        const uint4 *w4 = w3 + cols32;
        const uint4 *w5 = w4 + cols32;
        const uint4 *w6 = w5 + cols32;
        const uint4 *w7 = w6 + cols32;
        const float *s0 = scales + (long)r * ngroups;
        const float *s1 = s0 + ngroups;
        const float *s2 = s1 + ngroups;
        const float *s3 = s2 + ngroups;
        const float *s4 = s3 + ngroups;
        const float *s5 = s4 + ngroups;
        const float *s6 = s5 + ngroups;
        const float *s7 = s6 + ngroups;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0, a2 = a0, a3 = a0;
        float4 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = lane; i < cols32; i += WG_WARP) {
            const int g = (i << 5) >> log2group;
            const float4 *xr = x + (i << 3);
            wg_acc32(w0[i], xr, s0[g], a0);
            wg_acc32(w1[i], xr, s1[g], a1);
            wg_acc32(w2[i], xr, s2[g], a2);
            wg_acc32(w3[i], xr, s3[g], a3);
            wg_acc32(w4[i], xr, s4[g], a4);
            wg_acc32(w5[i], xr, s5[g], a5);
            wg_acc32(w6[i], xr, s6[g], a6);
            wg_acc32(w7[i], xr, s7[g], a7);
        }
        const float t0 = wg_warp_reduce((a0.x + a0.y) + (a0.z + a0.w));
        const float t1 = wg_warp_reduce((a1.x + a1.y) + (a1.z + a1.w));
        const float t2 = wg_warp_reduce((a2.x + a2.y) + (a2.z + a2.w));
        const float t3 = wg_warp_reduce((a3.x + a3.y) + (a3.z + a3.w));
        const float t4 = wg_warp_reduce((a4.x + a4.y) + (a4.z + a4.w));
        const float t5 = wg_warp_reduce((a5.x + a5.y) + (a5.z + a5.w));
        const float t6 = wg_warp_reduce((a6.x + a6.y) + (a6.z + a6.w));
        const float t7 = wg_warp_reduce((a7.x + a7.y) + (a7.z + a7.w));
        if (lane == 0) {
            out[r] = t0;
            out[r + 1] = t1;
            out[r + 2] = t2;
            out[r + 3] = t3;
            out[r + 4] = t4;
            out[r + 5] = t5;
            out[r + 6] = t6;
            out[r + 7] = t7;
        }
    }
}

// Row counts not divisible by four: one warp per row, same arithmetic.
__global__ __launch_bounds__(256) void wg_gemv_q4_vec32(const uint4 *__restrict__ w,
                                                        const float *__restrict__ scales,
                                                        const float4 *__restrict__ x,
                                                        float *__restrict__ out, int rows,
                                                        int cols, int ngroups, int log2group) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    const int cols32 = cols >> 5;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const uint4 *wr = w + (long)row * cols32;
        const float *sr = scales + (long)row * ngroups;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < cols32; i += WG_WARP) {
            const float s = sr[(i << 5) >> log2group];
            const float4 *xr = x + ((i << 5) >> 2);
            uint4 wv = wr[i];
            wg_acc8(wv.x, xr[0], xr[1], s, a);
            wg_acc8(wv.y, xr[2], xr[3], s, a);
            wg_acc8(wv.z, xr[4], xr[5], s, a);
            wg_acc8(wv.w, xr[6], xr[7], s, a);
        }
        float acc = wg_warp_reduce((a.x + a.y) + (a.z + a.w));
        if (lane == 0) out[row] = acc;
    }
}

// Any shape the vector path cannot take: odd 32-chunks, or a group that is not a
// multiple of 32. Same math, one weight per iteration.
__global__ __launch_bounds__(256) void wg_gemv_q4_scalar(const uint8_t *__restrict__ w,
                                                         const float *__restrict__ scales,
                                                         const float *__restrict__ x,
                                                         float *__restrict__ out, int rows,
                                                         int cols, int ngroups, int log2group) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const uint8_t *wr = w + (long)row * (cols >> 1);
        const float *sr = scales + (long)row * ngroups;
        float acc = 0.0f;
        for (int j = lane; j < cols; j += WG_WARP) {
            unsigned int b = wr[j >> 1];
            int n = (j & 1) ? (int)(b >> 4) : (int)(b & 0xFu);
            acc += (float)(n - 8) * sr[j >> log2group] * x[j];
        }
        acc = wg_warp_reduce(acc);
        if (lane == 0) out[row] = acc;
    }
}

// --- grouped int4 GEMV: one launch for a whole layer's experts --------------
//
// A decode layer asks for `top_k` experts (8 on a 30B-A3B) against the same
// input row. Computing them one at a time costs a launch *and* a stream sync
// each, which measured 16 syncs per layer, 768 per token and ~53 ms of a ~100 ms
// token — the syncs, not the arithmetic. These kernels take a device array of
// blob pointers and put every expert in one grid: a layer is two launches
// (gate/up, then down) and two syncs, whatever `top_k` is.
//
// `blockIdx.y` is the expert, so `rows` is still the row count per expert and no
// host work depends on the batch. The pointers are device addresses from the
// pager's slots; the blob index selects the matrix, never a branch in here.

__global__ __launch_bounds__(256) void wg_gemv_q4_grouped(
    const unsigned long long *__restrict__ qb, const unsigned long long *__restrict__ sb,
    const float4 *__restrict__ x, float *__restrict__ out, int rows, int cols, int ngroups,
    int log2group) {
    const int e = blockIdx.y;
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    const int cols32 = cols >> 5;
    const uint4 *w = (const uint4 *)qb[e];
    const float *scales = (const float *)sb[e];
    float *o = out + (long)e * rows;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const uint4 *wr = w + (long)row * cols32;
        const float *sr = scales + (long)row * ngroups;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < cols32; i += WG_WARP) {
            const float s = sr[(i << 5) >> log2group];
            const float4 *xr = x + ((i << 5) >> 2);
            uint4 wv = wr[i];
            wg_acc8(wv.x, xr[0], xr[1], s, a);
            wg_acc8(wv.y, xr[2], xr[3], s, a);
            wg_acc8(wv.z, xr[4], xr[5], s, a);
            wg_acc8(wv.w, xr[6], xr[7], s, a);
        }
        float acc = wg_warp_reduce((a.x + a.y) + (a.z + a.w));
        if (lane == 0) o[row] = acc;
    }
}

// The `down` projection of every expert at once: same grid, but expert `e` reads
// its own activation row (`x + e*cols`), because each expert produced its own
// hidden vector from the gate/up pass.
__global__ __launch_bounds__(256) void wg_gemv_q4_grouped_x(
    const unsigned long long *__restrict__ qb, const unsigned long long *__restrict__ sb,
    const float *__restrict__ xs, float *__restrict__ out, int rows, int cols, int ngroups,
    int log2group) {
    const int e = blockIdx.y;
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int stride = gridDim.x * WG_ROWS_PER_BLOCK;
    const int cols32 = cols >> 5;
    const uint4 *w = (const uint4 *)qb[e];
    const float *scales = (const float *)sb[e];
    const float4 *x = (const float4 *)(xs + (long)e * cols);
    float *o = out + (long)e * rows;
    for (int row = blockIdx.x * WG_ROWS_PER_BLOCK + wid; row < rows; row += stride) {
        const uint4 *wr = w + (long)row * cols32;
        const float *sr = scales + (long)row * ngroups;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < cols32; i += WG_WARP) {
            const float s = sr[(i << 5) >> log2group];
            const float4 *xr = x + ((i << 5) >> 2);
            uint4 wv = wr[i];
            wg_acc8(wv.x, xr[0], xr[1], s, a);
            wg_acc8(wv.y, xr[2], xr[3], s, a);
            wg_acc8(wv.z, xr[4], xr[5], s, a);
            wg_acc8(wv.w, xr[6], xr[7], s, a);
        }
        float acc = wg_warp_reduce((a.x + a.y) + (a.z + a.w));
        if (lane == 0) o[row] = acc;
    }
}

// --- device buffers owned by the pager --------------------------------------
//
// Expert slots are allocated once and refilled, never malloc/free per miss: a
// 2.4 MB cudaMalloc per miss would cost more than the read.

void *wg_alloc(size_t bytes) {
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    return p;
}

void wg_free(void *p) {
    if (p) cudaFree(p);
}

// Expert blobs arrive in pageable host memory (read from the page cache), and a
// pageable H2D copy is staged by the driver through its own pinned buffer at
// about half of PCIe. Staging through a small pinned ring instead costs one
// memcpy at RAM speed and lets the DMA run at line rate. The ring is what lets
// a batch of blobs queue without a sync per blob: `wg_copy_in_async` x N then
// one `wg_copy_wait`.
//
// The ring is **per thread**. Readers run one per drive queue and each used to
// draw from one shared ring with a plain cursor: two of them could pick the same
// slot, memcpy their blobs over each other, and one DMA then landed with the
// other expert's bytes. No error, no crash — just a slot whose weights were not
// the expert it was booked as, which showed up as a routing/logit difference
// only some runs. Per-thread staging also sizes the pinned set to the readers
// that actually copy (one buffer each on the synchronous path).
#define WG_STAGE_RING 8
static thread_local void *g_stage[WG_STAGE_RING];
static thread_local size_t g_stagecap[WG_STAGE_RING];
static thread_local int g_stage_next = 0;
// Copies this thread has queued on `g_copy` and not yet waited for. The ring
// must not reuse a slot while its DMA can still be reading it.
static thread_local int g_stage_live = 0;
// The synchronous path always completes before returning, so it needs one
// reusable buffer rather than the ring.
static thread_local void *g_sync = NULL;
static thread_local size_t g_synccap = 0;

static int wg_stage_slot(int i, size_t bytes) {
    if (g_stagecap[i] >= bytes) return 0;
    if (g_stage[i]) cudaFreeHost(g_stage[i]);
    g_stage[i] = NULL;
    g_stagecap[i] = 0;
    if (cudaHostAlloc(&g_stage[i], bytes, cudaHostAllocDefault) != cudaSuccess) {
        g_stage[i] = NULL;
        return -1;
    }
    g_stagecap[i] = bytes;
    return 0;
}

int wg_copy_in_async(void *dst, const void *host, size_t bytes) {
    if (wg_streams() != 0) return -1;
    if (g_stage_live == WG_STAGE_RING) {
        // This thread is at the ring's depth: retire its batch before reusing a
        // slot. A stream sync also covers every other thread's copies, which is
        // conservative and cannot invalidate their buffers (they own those).
        if (cudaStreamSynchronize(g_copy) != cudaSuccess) return -1;
        g_stage_live = 0;
        g_stage_next = 0;
    }
    int i = g_stage_next;
    g_stage_next = (g_stage_next + 1) % WG_STAGE_RING;
    if (wg_stage_slot(i, bytes) == 0) {
        memcpy(g_stage[i], host, bytes);
        int rc = (int)cudaMemcpyAsync(dst, g_stage[i], bytes, cudaMemcpyHostToDevice, g_copy);
        if (rc == 0) g_stage_live++;
        return rc;
    }
    // No pinned room: the driver stages it, at the slower rate.
    int rc = (int)cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, g_copy);
    if (rc == 0) g_stage_live++;
    return rc;
}

// Copies to and from page-locked host memory the caller owns (the pinned RAM
// expert tier): straight DMA with no staging ring. Queued on `g_copy` in order,
// so a device -> host save of a slot is complete before a later host -> device
// copy into the same slot; `wg_copy_wait` retires the lot.
int wg_copy_in_direct(void *dst, const void *host, size_t bytes) {
    if (wg_streams() != 0) return -1;
    return (int)cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, g_copy);
}

int wg_copy_out_async(void *host, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -1;
    return (int)cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, g_copy);
}

int wg_copy_wait(void) {
    if (wg_streams() != 0) return -1;
    int rc = (int)cudaStreamSynchronize(g_copy);
    g_stage_live = 0;
    g_stage_next = 0;
    return rc;
}

// Reader threads land expert blobs on their own stream and wait for it: the
// caller signals "expert ready" only after the copy is complete.
int wg_copy_in(void *dst, const void *host, size_t bytes) {
    if (wg_streams() != 0) return -1;
    if (g_synccap < bytes) {
        if (g_sync) cudaFreeHost(g_sync);
        g_sync = NULL;
        g_synccap = 0;
        if (cudaHostAlloc(&g_sync, bytes, cudaHostAllocDefault) != cudaSuccess) {
            // No pinned room: one blocking copy, same bytes, slower rate.
            g_sync = NULL;
            return (int)cudaMemcpy(dst, host, bytes, cudaMemcpyHostToDevice);
        }
        g_synccap = bytes;
    }
    memcpy(g_sync, host, bytes);
    if (cudaMemcpyAsync(dst, g_sync, bytes, cudaMemcpyHostToDevice, g_copy) != cudaSuccess) return -1;
    // The sync also retires anything this thread had left queued on the ring.
    int rc = (int)cudaStreamSynchronize(g_copy);
    g_stage_live = 0;
    g_stage_next = 0;
    return rc;
}

// Expert pager readers: each thread copies on its own stream and waits only
// for its own copy. On the shared `g_copy` stream every reader's sync also
// waited for the other seven readers' copies, so the parallel readers
// serialized on the PCIe leg. `pinned` sources (the reader's registered read
// buffer, a pinned RAM-tier slot) go straight to DMA; others are staged
// through this thread's pinned buffer first.
static thread_local cudaStream_t t_copy = NULL;
int wg_copy_in_reader(void *dst, const void *host, size_t bytes, int pinned) {
    if (wg_streams() != 0) return -1;
    if (!t_copy && cudaStreamCreateWithFlags(&t_copy, cudaStreamNonBlocking) != cudaSuccess) {
        t_copy = NULL;
        return -1;
    }
    const void *src = host;
    if (!pinned) {
        if (g_synccap < bytes) {
            if (g_sync) cudaFreeHost(g_sync);
            g_sync = NULL;
            g_synccap = 0;
            if (cudaHostAlloc(&g_sync, bytes, cudaHostAllocDefault) != cudaSuccess) {
                g_sync = NULL;
                return (int)cudaMemcpy(dst, host, bytes, cudaMemcpyHostToDevice);
            }
            g_synccap = bytes;
        }
        memcpy(g_sync, host, bytes);
        src = g_sync;
    }
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, t_copy) != cudaSuccess) return -1;
    return (int)cudaStreamSynchronize(t_copy);
}

// Device-to-device fill for the qwen4 expert cache: the miss staging arena is
// uploaded once, then copied into its cache slot on the compute stream.
int wg_copy_d2d(void *dst, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -1;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream);
}

// The other direction: a demoted KV blob lives in VRAM and has to come back to
// the host before attention can read it again. Same stream and the same
// synchronize, so a promoted blob is complete when this returns.
int wg_copy_out(void *host, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -1;
    if (cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, g_copy) != cudaSuccess) {
        return -1;
    }
    return (int)cudaStreamSynchronize(g_copy);
}

// --- host side -------------------------------------------------------------
//
// Scratch buffers are static and reused; the host side is single-threaded, and
// `math::matvec` refuses to run the CPU pool while the GPU path is active.
static float *g_x = NULL;
static int g_xcap = 0;
static float *g_out = NULL;
static int g_outcap = 0;
// Split-K partials: rows x splits floats, grown on demand like the rest.
static float *g_part = NULL;
static int g_partcap = 0;

static int wg_part_reserve(size_t n) {
    if ((size_t)g_partcap >= n) return 0;
    if (g_part) cudaFree(g_part);
    g_part = NULL;
    g_partcap = 0;
    if (cudaMalloc((void **)&g_part, n * sizeof(float)) != cudaSuccess) {
        g_part = NULL;
        return -1;
    }
    g_partcap = (int)n;
    return 0;
}

// Pinned staging. A pageable cudaMemcpy is staged through a driver bounce buffer
// and costs ~10-15 us per call regardless of size; at ~145 calls per token that
// was most of the wall clock for a small model. Pinned buffers drop it to a few
// microseconds.
static float *h_x = NULL;
static float *h_out = NULL;
static size_t h_cap = 0;

static int wg_ensure_host(size_t need) {
    if (h_cap >= need) return 0;
    if (h_x) cudaFreeHost(h_x);
    if (h_out) cudaFreeHost(h_out);
    h_x = NULL;
    h_out = NULL;
    h_cap = 0;
    if (cudaHostAlloc((void **)&h_x, (size_t)need * sizeof(float), cudaHostAllocDefault) !=
        cudaSuccess) {
        return -1;
    }
    if (cudaHostAlloc((void **)&h_out, (size_t)need * sizeof(float), cudaHostAllocDefault) !=
        cudaSuccess) {
        cudaFreeHost(h_x);
        h_x = NULL;
        return -1;
    }
    h_cap = need;
    return 0;
}

// Size the scratch buffers for a call. Split out of `wg_begin` because the
// grouped kernels move `experts x rows` floats rather than `rows`.
static int wg_reserve(size_t in_floats, size_t out_floats) {
    if (wg_streams() != 0) return -1;
    if ((size_t)g_xcap < in_floats) {
        if (g_x) cudaFree(g_x);
        if (cudaMalloc((void **)&g_x, in_floats * sizeof(float)) != cudaSuccess) {
            g_x = NULL;
            g_xcap = 0;
            return -1;
        }
        g_xcap = (int)in_floats;
    }
    if ((size_t)g_outcap < out_floats) {
        if (g_out) cudaFree(g_out);
        if (cudaMalloc((void **)&g_out, out_floats * sizeof(float)) != cudaSuccess) {
            g_out = NULL;
            g_outcap = 0;
            return -1;
        }
        g_outcap = (int)out_floats;
    }
    return wg_ensure_host(in_floats > out_floats ? in_floats : out_floats);
}

// Stage the input, size the scratch buffers. Shared by both dtypes.
static int wg_begin(int rows, int cols, const float *x_host) {
    if (wg_reserve((size_t)cols, (size_t)rows) != 0) return -1;
    memcpy(h_x, x_host, (size_t)cols * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess) {
        return -1;
    }
    return 0;
}

// Copy the result home, wait.
static int wg_finish(size_t out_floats, float *out_host) {
    if (cudaMemcpyAsync(h_out, g_out, out_floats * sizeof(float), cudaMemcpyDeviceToHost,
                        g_stream) != cudaSuccess) {
        return -1;
    }
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    memcpy(out_host, h_out, out_floats * sizeof(float));
    return 0;
}

// Bias add, then the shared copy-home.
static int wg_end(int rows, float *out_host, const float *bias) {
    if (bias) add_bias_kernel<<<(rows + 255) / 256, 256, 0, g_stream>>>(g_out, bias, rows);
    return wg_finish((size_t)rows, out_host);
}

static int wg_grid(int rows) {
    int grid = (rows + WG_ROWS_PER_BLOCK - 1) / WG_ROWS_PER_BLOCK;
    return grid > 65535 ? 65535 : grid;
}

// Same, for the four-rows-per-warp kernel: a block covers 32 rows.
static int wg_grid_rows4(int rows) {
    int per_block = WG_WARPS * WG_ROWS_PER_WARP;
    int grid = (rows + per_block - 1) / per_block;
    return grid > 65535 ? 65535 : grid;
}

// A block covers 64 rows with eight per warp.
static int wg_grid_rows8(int rows) {
    int per_block = WG_WARPS * WG_ROWS8;
    int grid = (rows + per_block - 1) / per_block;
    return grid > 65535 ? 65535 : grid;
}

// --- grouped int4 GEMV: host side -------------------------------------------
//
// Rebuffered on size change only: a layer's expert count is fixed for the run, so
// these allocate once. The pointer arrays are a few hundred bytes; the upload is
// on the compute stream, ahead of the kernel that reads them.
static uint64_t *d_qb = NULL;
static uint64_t *d_sb = NULL;
static int d_bcap = 0;

static int wg_bases(int n, const void *qb, const void *sb) {
    if (d_bcap < n) {
        if (d_qb) cudaFree(d_qb);
        if (d_sb) cudaFree(d_sb);
        d_qb = NULL;
        d_sb = NULL;
        d_bcap = 0;
        if (cudaMalloc((void **)&d_qb, (size_t)n * sizeof(uint64_t)) != cudaSuccess) return -1;
        if (cudaMalloc((void **)&d_sb, (size_t)n * sizeof(uint64_t)) != cudaSuccess) {
            cudaFree(d_qb);
            d_qb = NULL;
            return -1;
        }
        d_bcap = n;
    }
    if (cudaMemcpyAsync(d_qb, qb, (size_t)n * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    if (cudaMemcpyAsync(d_sb, sb, (size_t)n * sizeof(uint64_t), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    return 0;
}

int wg_gemv_q4_batch(const void *qb, const void *sb, int n, int rows, int cols, int log2group,
                     const float *x_host, float *out_host) {
    int group = 1 << log2group;
    if (n <= 0 || n > 65535 || rows <= 0 || cols <= 0 || (cols & 31) != 0 || (group & 31) != 0) {
        return -1;
    }
    if (wg_reserve((size_t)cols, (size_t)n * (size_t)rows) != 0) return -1;
    if (wg_bases(n, qb, sb) != 0) return -1;
    memcpy(h_x, x_host, (size_t)cols * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    dim3 grid((unsigned)wg_grid(rows), (unsigned)n);
    wg_gemv_q4_grouped<<<grid, 256, 0, g_stream>>>(
        (const unsigned long long *)d_qb, (const unsigned long long *)d_sb, (const float4 *)g_x,
        g_out, rows, cols, (cols + group - 1) / group, log2group);
    return wg_finish((size_t)n * (size_t)rows, out_host);
}

int wg_gemv_q4_batch_x(const void *qb, const void *sb, int n, int rows, int cols, int log2group,
                       const float *x_host, float *out_host) {
    int group = 1 << log2group;
    if (n <= 0 || n > 65535 || rows <= 0 || cols <= 0 || (cols & 31) != 0 || (group & 31) != 0) {
        return -1;
    }
    if (wg_reserve((size_t)n * (size_t)cols, (size_t)n * (size_t)rows) != 0) return -1;
    if (wg_bases(n, qb, sb) != 0) return -1;
    memcpy(h_x, x_host, (size_t)n * (size_t)cols * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, (size_t)n * (size_t)cols * sizeof(float),
                        cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
        return -1;
    }
    dim3 grid((unsigned)wg_grid(rows), (unsigned)n);
    wg_gemv_q4_grouped_x<<<grid, 256, 0, g_stream>>>(
        (const unsigned long long *)d_qb, (const unsigned long long *)d_sb, g_x, g_out, rows, cols,
        (cols + group - 1) / group, log2group);
    return wg_finish((size_t)n * (size_t)rows, out_host);
}

// Kernel choice for a resident f32 weight, shared by the staged entry point and
// the device-resident decode, so both run the same kernel on the same shapes.
static void wg_f32_dispatch(const float *w, int rows, int cols, const float *x, float *out) {
    int grid = wg_grid(rows);
    if ((cols & 3) == 0) {
        wg_gemv_vec4<<<grid, 256, 0, g_stream>>>((const float4 *)w, (const float4 *)x, out, rows,
                                    cols >> 2);
    } else {
        wg_gemv_scalar<<<grid, 256, 0, g_stream>>>(w, x, out, rows, cols);
    }
}

int wg_gemv(const float *w, int rows, int cols, const float *x_host, float *out_host,
            const float *bias) {
    if (wg_begin(rows, cols, x_host) != 0) return -1;
    wg_f32_dispatch(w, rows, cols, g_x, g_out);
    return wg_end(rows, out_host, bias);
}

static void wg_bf16_dispatch(const uint16_t *w, int rows, int cols, const float *x, float *out) {
    int grid = wg_grid(rows);
    if ((cols & 7) == 0) {
        wg_gemv_bf16_vec8<<<grid, 256, 0, g_stream>>>((const uint4 *)w, (const float4 *)x, out, rows,
                                         cols >> 3);
    } else {
        wg_gemv_bf16_scalar<<<grid, 256, 0, g_stream>>>(w, x, out, rows, cols);
    }
}

int wg_gemv_bf16(const uint16_t *w, int rows, int cols, const float *x_host, float *out_host,
                 const float *bias) {
    if (wg_begin(rows, cols, x_host) != 0) return -1;
    wg_bf16_dispatch(w, rows, cols, g_x, g_out);
    return wg_end(rows, out_host, bias);
}

// Column splits per expert projection. 0 and 1 both mean unsplit; the value is
// read once so the choice cannot change per call, and stays a switch so the same
// binary can A/B the split counts.
static int wg_splitk(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("WEAVER_SPLITK");
        n = (e != NULL) ? atoi(e) : 0;
        if (n < 0) n = 0;
        if (n > 16) n = 16;
    }
    return n;
}

// Occupancy map, one binary, 768 gate/up calls of ~1.18 MB each (2026-11-09):
//
//   kernel            rows/block   blocks   A2KERNEL single_ms
//   rows8                    64       12    14.3-16.2
//   rows4                    32       24    13.6-14.4
//   rows4 + split-K x2       32       48    20.6-21.5
//   rows4 + split-K x4       32       96    24.1
//   rows4 + split-K x8       32      192    33.2
//   vec32 (one row/warp)      8       96    22.9-23.0
//
// Blocks are not the constraint. Going up from 24 is monotonically worse, and
// vec32 shows the other half of it: one row per warp reads the activation slice
// once per row instead of once per four, so it buys blocks with bytes. What this
// card reaches is ~60 GB/s at 1.18 MB per call, flat across the good end of the
// grid, and the grouped path (13.5-14.6 ms for the same bytes) agrees. The knobs
// stay so the same binary can re-run the comparison on another card.
static int wg_vec32_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("WEAVER_VEC32");
        on = (e != NULL && e[0] == '1') ? 1 : 0;
    }
    return on;
}

// Read once: the kernel choice must not depend on the environment per call, but
// making it a switch keeps the same-binary A/B available.
static int wg_rows8_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("WEAVER_ROWS8");
        on = (e != NULL && e[0] == '1') ? 1 : 0;
    }
    return on;
}

// Kernel choice for a 4-bit weight; see the occupancy notes above. Shared by
// the staged entry point and the device-resident decode.
static void wg_q4_dispatch(const uint8_t *w, const float *scales, int rows, int cols,
                           int log2group, const float *x, float *out) {
    int group = 1 << log2group;
    int ngroups = (cols + group - 1) / group;
    if ((cols & 31) == 0 && (group & 31) == 0) {
        // Eight rows per warp is opt-in. It halves activation traffic per weight
        // and measured *slower* here: 16.2 ms against 14.6 ms for the same 768
        // calls in one binary (15.3 against 14.4 across runs). Thirty-two live
        // accumulators plus the activation registers cost more occupancy than the
        // saved loads return; four rows is the local optimum for this shape on 24
        // SMs. Decode differences were inside the run-to-run spread, so the kernel
        // bench is the discriminator. The switch stays so the comparison can be
        // re-run on another card without a rebuild.
        const int sk = wg_splitk();
        if (sk > 1 && (rows & (WG_ROWS_PER_WARP - 1)) == 0 && (cols >> 5) >= sk &&
            wg_part_reserve((size_t)rows * (size_t)sk) == 0) {
            dim3 g((unsigned)wg_grid_rows4(rows), (unsigned)sk);
            wg_gemv_q4_rows4_sk<<<g, 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)x, g_part, rows, cols, ngroups,
                log2group, sk);
            wg_reduce_sk<<<(rows + 255) / 256, 256, 0, g_stream>>>(g_part, out, rows, sk);
        } else if (wg_rows8_on() && (rows & (WG_ROWS8 - 1)) == 0) {
            wg_gemv_q4_rows8<<<wg_grid_rows8(rows), 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)x, out, rows, cols, ngroups,
                log2group);
        } else if (wg_vec32_on() || (rows & (WG_ROWS_PER_WARP - 1)) != 0) {
            wg_gemv_q4_vec32<<<wg_grid(rows), 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)x, out, rows, cols, ngroups,
                log2group);
        } else {
            wg_gemv_q4_rows4<<<wg_grid_rows4(rows), 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)x, out, rows, cols, ngroups,
                log2group);
        }
    } else {
        wg_gemv_q4_scalar<<<wg_grid(rows), 256, 0, g_stream>>>(w, scales, x, out, rows, cols,
                                                             ngroups, log2group);
    }
}

int wg_gemv_q4(const uint8_t *w, const float *scales, int rows, int cols, int log2group,
               const float *x_host, float *out_host, const float *bias) {
    if (wg_begin(rows, cols, x_host) != 0) return -1;
    wg_q4_dispatch(w, scales, rows, cols, log2group, g_x, g_out);
    return wg_end(rows, out_host, bias);
}

// Several 4-bit weights against one input, written back to back: one staging
// copy and one readback for the group. The query-side projections of a layer
// share their input, so decode used to pay six copies, six launches and six
// stream syncs a layer application; the group pays one copy and one sync, and
// the weight arithmetic is byte-for-byte the same kernel per matrix.
int wg_gemv_q4_many(int n, const void *qb, const void *sb, const int *rows, int cols,
                    int log2group, const float *x_host, float *out_host) {
    int group = 1 << log2group;
    if (n <= 0 || cols <= 0 || (cols & 31) != 0 || (group & 31) != 0) return -1;
    size_t total = 0;
    for (int i = 0; i < n; i++) {
        if (rows[i] <= 0) return -1;
        total += (size_t)rows[i];
    }
    if (wg_reserve((size_t)cols, total) != 0) return -1;
    memcpy(h_x, x_host, (size_t)cols * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess) {
        return -1;
    }
    const unsigned long long *qq = (const unsigned long long *)qb;
    const unsigned long long *ss = (const unsigned long long *)sb;
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        wg_q4_dispatch((const uint8_t *)qq[i], (const float *)ss[i], rows[i], cols, log2group,
                       g_x, g_out + off);
        off += (size_t)rows[i];
    }
    return wg_finish(total, out_host);
}

}  // extern "C" — the tensor-core GEMM below is a template

// --- tensor-core GEMM: prefill, many tokens against one resident weight --------
//
// Prefill used to run one GEMV per token per projection, so an n-token prompt read
// every weight n times and paid n launches and n stream syncs. This multiplies all
// n tokens at once: `out[t*rows + r] = w[r] . x[t] (+ bias[r])`, with the weights
// read once per 64 tokens and the products on the tensor cores
// (`mma.sync.m16n8k16`, fp16 in, fp32 accumulate).
//
// Numerics, and why they are bounded rather than bit-identical:
//
// * **q4 weights enter exactly.** The tensor core sees the integer nibble value
//   (-8..7, exact in fp16). The f32 group scale is applied in f32 to the partial
//   sum of each 32-column stage, which is exact because a stage never straddles
//   a group (`group % 32 == 0` is required).
// * **bf16 weights enter as fp16.** bf16 -> fp16 is exact for every normal fp16
//   value (fp16 has three more mantissa bits); only weights below 2^-14 lose bits
//   to fp16's subnormal range, an absolute error <= 2^-25 each.
// * **Activations are rounded to fp16 once**, after a power-of-two scale per token
//   that puts the row's largest magnitude in [2^9, 2^10) — the scale is exact, and
//   it rules out overflow (fp16 tops out at 65504) whatever the activations'
//   magnitude. That rounding is at most 2^-11 relative per element.
//
// So per output `|got - want| <= 2^-11 * sum_k |w_k x_k|` plus f32 accumulation
// noise, and the test checks that bound.

#include <cuda_fp16.h>
#include <mma.h>

#define GM_BM 64
#define GM_BN 64
#define GM_BK 32
#define GM_LD (GM_BK + 8)  // halves per smem row: 80 B, conflict-free fragment loads

// sm_75 has `mma` at k8 only: a k16 product is the k8 product of its first
// half (a0, a1, b0: columns 0-7) plus that of its second (a2, a3, b1).
__device__ __forceinline__ void wg_mma1688(float *c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void wg_mma16816(float *c, const uint32_t *a, const uint32_t *b) {
#if WG_SM75
    wg_mma1688(c, a[0], a[1], b[0]);
    wg_mma1688(c, a[2], a[3], b[1]);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ uint32_t wg_h2bits(__half2 h) {
    return *reinterpret_cast<uint32_t *>(&h);
}

// Byte j of `word` (two nibbles, low first) -> a half2 of their signed values.
__device__ __forceinline__ uint32_t wg_nib2(unsigned int word, int j) {
    return wg_h2bits(__halves2half2(__int2half_rn((int)((word >> (8 * j)) & 0xFu) - 8),
                                    __int2half_rn((int)((word >> (8 * j + 4)) & 0xFu) - 8)));
}

// bf16 pair -> fp16 pair, through f32 (exact in, one rounding out).
__device__ __forceinline__ uint32_t wg_bf2h2(unsigned int packed) {
    return wg_h2bits(__floats2half2_rn(wg_half_lo(packed), wg_half_hi(packed)));
}

// x[t] -> fp16, scaled by a power of two so the row's max magnitude sits in
// [2^9, 2^10). One block per token.
__global__ __launch_bounds__(256) void wg_x_to_half(const float *__restrict__ x,
                                                    __half *__restrict__ xh,
                                                    float *__restrict__ xs, int cols) {
    const int t = blockIdx.x;
    const float *xr = x + (long)t * cols;
    __shared__ float red[256];
    float m = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 256) m = fmaxf(m, fabsf(xr[i]));
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    m = red[0];
    int e = 0;
    if (m > 0.0f && isfinite(m)) frexpf(m, &e);  // m = f * 2^e, f in [0.5, 1)
    const float inv = ldexpf(1.0f, 10 - e);
    if (threadIdx.x == 0) xs[t] = ldexpf(1.0f, e - 10);
    for (int i = threadIdx.x; i < cols; i += 256) {
        xh[(long)t * cols + i] = __float2half_rn(xr[i] * inv);
    }
}

template <bool Q4>
__global__ __launch_bounds__(128) void wg_gemm_tc(const void *__restrict__ wv,
                                                  const float *__restrict__ scales,
                                                  const __half *__restrict__ xh,
                                                  const float *__restrict__ xs,
                                                  float *__restrict__ out,
                                                  const float *__restrict__ bias, int rows,
                                                  int cols, int n, int ngroups, int log2group) {
    __shared__ __align__(16) __half Ws[GM_BM * GM_LD];
    __shared__ __align__(16) __half Xs[GM_BN * GM_LD];
    __shared__ float Ss[GM_BM];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int m0 = blockIdx.x * GM_BM, n0 = blockIdx.y * GM_BN;
    const int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += GM_BK) {
        if (Q4) {
            // One uint4 is a row's 32 weights of this stage.
            if (tid < GM_BM) {
                const int r = m0 + tid;
                uint4 v = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
                float s = 0.0f;
                if (r < rows) {
                    v = ((const uint4 *)wv)[(long)r * (cols >> 5) + (k0 >> 5)];
                    s = scales[(long)r * ngroups + (k0 >> log2group)];
                }
                uint4 *dst = (uint4 *)(Ws + tid * GM_LD);
                const unsigned int wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dst[q] = make_uint4(wg_nib2(wd[q], 0), wg_nib2(wd[q], 1), wg_nib2(wd[q], 2),
                                        wg_nib2(wd[q], 3));
                }
                Ss[tid] = s;
            }
        } else {
            for (int i = tid; i < GM_BM * 4; i += 128) {
                const int rr = i >> 2, c8 = (i & 3) * 8, r = m0 + rr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < rows) v = *(const uint4 *)((const uint16_t *)wv + (long)r * cols + k0 + c8);
                *(uint4 *)(Ws + rr * GM_LD + c8) =
                    make_uint4(wg_bf2h2(v.x), wg_bf2h2(v.y), wg_bf2h2(v.z), wg_bf2h2(v.w));
            }
        }
        for (int i = tid; i < GM_BN * 4; i += 128) {
            const int tt = i >> 2, c8 = (i & 3) * 8, t = n0 + tt;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < n) v = *(const uint4 *)(xh + (long)t * cols + k0 + c8);
            *(uint4 *)(Xs + tt * GM_LD + c8) = v;
        }
        __syncthreads();

        float part[2][4][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) part[i][j][k] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const __half *p = Ws + (wm + mi * 16 + g) * GM_LD + kk + 2 * tig;
                a[mi][0] = *(const uint32_t *)p;
                a[mi][1] = *(const uint32_t *)(p + 8 * GM_LD);
                a[mi][2] = *(const uint32_t *)(p + 8);
                a[mi][3] = *(const uint32_t *)(p + 8 * GM_LD + 8);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const __half *p = Xs + (wn + ni * 8 + g) * GM_LD + kk + 2 * tig;
                b[ni][0] = *(const uint32_t *)p;
                b[ni][1] = *(const uint32_t *)(p + 8);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    wg_mma16816(Q4 ? part[mi][ni] : acc[mi][ni], a[mi], b[ni]);
        }
        if (Q4) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float s0 = Ss[wm + mi * 16 + g], s1 = Ss[wm + mi * 16 + g + 8];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] += part[mi][ni][0] * s0;
                    acc[mi][ni][1] += part[mi][ni][1] * s0;
                    acc[mi][ni][2] += part[mi][ni][2] * s1;
                    acc[mi][ni][3] += part[mi][ni][3] * s1;
                }
            }
        }
        __syncthreads();
    }

    // c0,c1: row g, tokens 2*tig, 2*tig+1; c2,c3: row g+8, same tokens.
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = m0 + wm + mi * 16 + g + (e >> 1) * 8;
                const int t = n0 + wn + ni * 8 + 2 * tig + (e & 1);
                if (r < rows && t < n) {
                    float v = acc[mi][ni][e] * xs[t];
                    if (bias) v += bias[r];
                    out[(long)t * rows + r] = v;
                }
            }
        }
    }
}

// --- the 4-bit GEMM, second form: bigger tiles, a pipelined k loop -----------
//
// `wg_gemm_tc<true>` measured ~5.9 TFLOP/s on the 9B's projections, a quarter of
// what the tensor cores do at fp16 in, fp32 accumulate: every k-step loaded its
// tiles with plain loads and then waited for them, only half the threads
// dequantized the weights, and a 64-row tile read each activation tile for 64
// rows only. This form keeps every output's arithmetic exactly as it was — the
// same fp16 operands, the same `mma.m16n8k16` sequence over k, the same partial
// sum per 32-column stage scaled by its group's f32 scale — so it is
// bit-identical to `wg_gemm_tc<true>`, and changes only the schedule:
//
// * 128 rows x 64 tokens per block, 256 threads (8 warps of 32 x 32): each
//   activation tile serves twice the rows.
// * k advances 64 columns at a time (two 32-column stages, scaled separately).
// * the raw tiles (packed nibbles, fp16 activations) are fetched with
//   `cp.async` into a double buffer, so stage s+1 is in flight while stage s
//   is multiplied.
// * every thread dequantizes: half a row's 64 weights each, with the exact
//   0x6400 trick (fp16 1024 + nibble, minus 1032) instead of int->half
//   conversions.
//
// It needs `cols % 64 == 0`; other shapes keep `wg_gemm_tc<true>`.

#define G2_BM 128
#define G2_BN 64
#define G2_BK 64
#define G2_LD (G2_BK + 8)  // halves per smem row: 144 B, the same conflict-free offset pattern

// On sm_75 the copies are plain synchronous loads and stores: the double
// buffer then fills in order, and the commit and wait have nothing to do.
__device__ __forceinline__ void g2_cp16(void *smem, const void *gmem) {
#if WG_SM75
    *(uint4 *)smem = *(const uint4 *)gmem;
#else
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
#endif
}
__device__ __forceinline__ void g2_commit() {
#if !WG_SM75
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void g2_wait() {
#if !WG_SM75
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// Four packed bytes (eight nibbles, low first) -> four half2 of nibble - 8, exact.
__device__ __forceinline__ uint4 g2_deq8(unsigned int w) {
    const unsigned int lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    // byte j's (lo, hi) pair -> half2 bits 0x6400|lo , 0x6400|hi (1024 + nibble).
    const unsigned int p0 = 0x64006400u | (lo & 0xFFu) | ((hi & 0xFFu) << 16);
    const unsigned int p1 = 0x64006400u | ((lo >> 8) & 0xFFu) | (((hi >> 8) & 0xFFu) << 16);
    const unsigned int p2 = 0x64006400u | ((lo >> 16) & 0xFFu) | (((hi >> 16) & 0xFFu) << 16);
    const unsigned int p3 = 0x64006400u | (lo >> 24) | ((hi >> 24) << 16);
    const __half2 k = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));  // 1032
    uint4 r;
    __half2 h;
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p0), k);
    r.x = *reinterpret_cast<uint32_t *>(&h);
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p1), k);
    r.y = *reinterpret_cast<uint32_t *>(&h);
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p2), k);
    r.z = *reinterpret_cast<uint32_t *>(&h);
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p3), k);
    r.w = *reinterpret_cast<uint32_t *>(&h);
    return r;
}

// One 128 x 64 output tile: rows m0.., tokens n0.. of `out[t*rows + r]`.
__device__ __forceinline__ void g2_tile(const void *__restrict__ wv, const float *__restrict__ scales,
                                        const __half *__restrict__ xh, const float *__restrict__ xs,
                                        float *__restrict__ out, const float *__restrict__ bias,
                                        int rows, int cols, int n, int ngroups, int log2group,
                                        int m0, int n0) {
    __shared__ __align__(16) uint4 Wr[2][G2_BM][2];           // raw nibbles: 32 B a row a stage
    __shared__ __align__(16) __half Xs[2][G2_BN * G2_LD];     // fp16 activations
    __shared__ __align__(16) __half Wh[G2_BM * G2_LD];        // dequantized weights
    __shared__ float Ss[2][G2_BM];                            // the two 32-column stages' scales
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    const int nst = cols / G2_BK;
    const long wrow = cols >> 5;  // uint4 per weight row

    auto load = [&](int s, int b) {
        const int k0 = s * G2_BK;
        {   // weights: 128 rows x 2 uint4, one per thread
            const int rr = tid >> 1, part = tid & 1, r = m0 + rr;
            if (r < rows) {
                g2_cp16(&Wr[b][rr][part], (const uint4 *)wv + (long)r * wrow + (k0 >> 5) + part);
            } else {
                Wr[b][rr][part] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            }
        }
#pragma unroll
        for (int i = tid; i < G2_BN * 8; i += 256) {  // activations: 64 tokens x 8 uint4
            const int tt = i >> 3, c8 = (i & 7) * 8, t = n0 + tt;
            __half *dst = &Xs[b][tt * G2_LD + c8];
            if (t < n) {
                g2_cp16(dst, xh + (long)t * cols + k0 + c8);
            } else {
                *(uint4 *)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    load(0, 0);
    g2_commit();
    for (int s = 0; s < nst; ++s) {
        const int b = s & 1;
        if (s + 1 < nst) {
            load(s + 1, b ^ 1);
            g2_commit();
            g2_wait<1>();
        } else {
            g2_wait<0>();
        }
        __syncthreads();
        {   // dequantize stage s: thread -> (row, 32-column half)
            const int rr = tid >> 1, part = tid & 1;
            const uint4 v = Wr[b][rr][part];
            uint4 *dst = (uint4 *)(Wh + rr * G2_LD + part * 32);
            dst[0] = g2_deq8(v.x);
            dst[1] = g2_deq8(v.y);
            dst[2] = g2_deq8(v.z);
            dst[3] = g2_deq8(v.w);
            const int r = m0 + rr;
            const int k0 = s * G2_BK + part * 32;
            Ss[part][rr] = r < rows ? scales[(long)r * ngroups + (k0 >> log2group)] : 0.0f;
        }
        __syncthreads();
        const __half *xb = Xs[b];
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            float part[2][4][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int k = 0; k < 4; ++k) part[i][j][k] = 0.0f;
#pragma unroll
            for (int kk = st * 32; kk < st * 32 + 32; kk += 16) {
                uint32_t a[2][4], bb[4][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const __half *p = Wh + (wm + mi * 16 + g) * G2_LD + kk + 2 * tig;
                    a[mi][0] = *(const uint32_t *)p;
                    a[mi][1] = *(const uint32_t *)(p + 8 * G2_LD);
                    a[mi][2] = *(const uint32_t *)(p + 8);
                    a[mi][3] = *(const uint32_t *)(p + 8 * G2_LD + 8);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const __half *p = xb + (wn + ni * 8 + g) * G2_LD + kk + 2 * tig;
                    bb[ni][0] = *(const uint32_t *)p;
                    bb[ni][1] = *(const uint32_t *)(p + 8);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) wg_mma16816(part[mi][ni], a[mi], bb[ni]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float s0 = Ss[st][wm + mi * 16 + g], s1 = Ss[st][wm + mi * 16 + g + 8];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] += part[mi][ni][0] * s0;
                    acc[mi][ni][1] += part[mi][ni][1] * s0;
                    acc[mi][ni][2] += part[mi][ni][2] * s1;
                    acc[mi][ni][3] += part[mi][ni][3] * s1;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = m0 + wm + mi * 16 + g + (e >> 1) * 8;
                const int t = n0 + wn + ni * 8 + 2 * tig + (e & 1);
                if (r < rows && t < n) {
                    float v = acc[mi][ni][e] * xs[t];
                    if (bias) v += bias[r];
                    out[(long)t * rows + r] = v;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void wg_gemm_q4v2(const void *__restrict__ wv,
                                                    const float *__restrict__ scales,
                                                    const __half *__restrict__ xh,
                                                    const float *__restrict__ xs,
                                                    float *__restrict__ out,
                                                    const float *__restrict__ bias, int rows,
                                                    int cols, int n, int ngroups, int log2group) {
    g2_tile(wv, scales, xh, xs, out, bias, rows, cols, n, ngroups, log2group,
            blockIdx.x * G2_BM, blockIdx.y * G2_BN);
}

// --- the 4-bit GEMM, third forms: a little precision for tensor-core rate ------
//
// `g2_tile` runs fp16 x fp16 -> fp32 at ~22-23 TFLOP/s; the card's raw mma
// rate for that mode is ~27 (`bench` note in GOALS.md), and half of fp16 with
// fp16 accumulate (~53) and a quarter of s8 x s8 -> s32 (~107). Two opt-in forms
// move to the faster modes, selected by `WEAVER_GEMM_MODE`:
//
//   f16acc  weights as exact (q / 8) fp16, the same fp16 activations, but the
//           32-column group's partial sum accumulates in fp16 (two k16 mmas) and
//           is promoted to the f32 total, scaled by the group's scale, per group.
//           |x| < 1024 and |q/8| <= 1 keep a 32-term partial under 32768.
//   w4a8    weights unpacked to int8 exactly (q in -8..7), activations quantized
//           per token and per 32 columns to int8 (`wg_x_to_i8`), one s8 mma per
//           32-column group, the s32 result converted and scaled by the weight
//           group's scale times the activation group's scale.
//
// Mode 0 (the default) never reaches this code.

#define G3_LDB 80  // bytes per int8 smem row: 20 words, conflict-free for a 4-byte fragment read

__device__ __forceinline__ void g2_cp8(void *smem, const void *gmem) {
#if WG_SM75
    *(uint2 *)smem = *(const uint2 *)gmem;
#else
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
#endif
}

// int8 `mma` at k32 is sm_80+; on sm_75 the w4a8 GEMM is never chosen
// (`wg_gemm_mode`), so this is unreachable there.
__device__ __forceinline__ void wg_mma_s8(int *c, const uint32_t *a, const uint32_t *b) {
#if WG_SM75
    __trap();
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ void wg_mma_s8_init(int *d, const uint32_t *a, const uint32_t *b, int init) {
#if WG_SM75
    __trap();
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(init));
#endif
}
__device__ __forceinline__ void wg_mma_f16(uint32_t *c, const uint32_t *a, const uint32_t *b) {
#if WG_SM75
    // Two k8 products, as in `wg_mma16816`.
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Eight nibbles (low first) -> eight (q / 8) fp16, exact: 0x5800 | n is 128 + n/8.
__device__ __forceinline__ uint4 g3_deq8_eighth(unsigned int w) {
    const unsigned int lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    const unsigned int p0 = 0x58005800u | (lo & 0xFFu) | ((hi & 0xFFu) << 16);
    const unsigned int p1 = 0x58005800u | ((lo >> 8) & 0xFFu) | (((hi >> 8) & 0xFFu) << 16);
    const unsigned int p2 = 0x58005800u | ((lo >> 16) & 0xFFu) | (((hi >> 16) & 0xFFu) << 16);
    const unsigned int p3 = 0x58005800u | (lo >> 24) | ((hi >> 24) << 16);
    const __half2 k = __halves2half2(__ushort_as_half(0x5808u), __ushort_as_half(0x5808u));  // 129
    uint4 r;
    __half2 h;
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p0), k);
    r.x = *reinterpret_cast<uint32_t *>(&h);
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p1), k);
    r.y = *reinterpret_cast<uint32_t *>(&h);
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p2), k);
    r.z = *reinterpret_cast<uint32_t *>(&h);
    h = __hsub2(*reinterpret_cast<const __half2 *>(&p3), k);
    r.w = *reinterpret_cast<uint32_t *>(&h);
    return r;
}

// Eight nibbles (low first) -> eight int8 (n - 8), exact, as two words.
__device__ __forceinline__ uint2 g3_deq8_i8(unsigned int w) {
    const unsigned int lo = ((w & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u;
    const unsigned int hi = (((w >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u;
    // bytes are (n - 8) + 128; flipping the top bit leaves the two's complement of n - 8
    uint2 r;
    r.x = __byte_perm(lo, hi, 0x5140) ^ 0x80808080u;
    r.y = __byte_perm(lo, hi, 0x7362) ^ 0x80808080u;
    return r;
}

// Activations to int8, one warp per (token, 32-column group): scale = max|xh| / 127.
__global__ __launch_bounds__(256) void wg_x_to_i8(const __half *__restrict__ xh,
                                                  signed char *__restrict__ xq,
                                                  float *__restrict__ xa, long groups) {
    const long gi = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (gi >= groups) return;
    const int lane = threadIdx.x & 31;
    const float v = __half2float(xh[gi * 32 + lane]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    xq[gi * 32 + lane] = (signed char)__float2int_rn(v / sc);
    if (lane == 0) xa[gi] = sc;
}

// One 128 x 64 output tile, f16acc form.
__device__ __forceinline__ void g3_tile_f16(const void *__restrict__ wv, const float *__restrict__ scales,
                                            const __half *__restrict__ xh, const float *__restrict__ xs,
                                            float *__restrict__ out, const float *__restrict__ bias,
                                            int rows, int cols, int n, int ngroups, int log2group,
                                            int m0, int n0) {
    __shared__ __align__(16) uint4 Wr[2][G2_BM][2];
    __shared__ __align__(16) __half Xs[2][G2_BN * G2_LD];
    __shared__ __align__(16) __half Wh[G2_BM * G2_LD];
    __shared__ float Ss[2][G2_BM];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    const int nst = cols / G2_BK;
    const long wrow = cols >> 5;

    auto load = [&](int s, int b) {
        const int k0 = s * G2_BK;
        {
            const int rr = tid >> 1, part = tid & 1, r = m0 + rr;
            if (r < rows) {
                g2_cp16(&Wr[b][rr][part], (const uint4 *)wv + (long)r * wrow + (k0 >> 5) + part);
            } else {
                Wr[b][rr][part] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            }
        }
#pragma unroll
        for (int i = tid; i < G2_BN * 8; i += 256) {
            const int tt = i >> 3, c8 = (i & 7) * 8, t = n0 + tt;
            __half *dst = &Xs[b][tt * G2_LD + c8];
            if (t < n) {
                g2_cp16(dst, xh + (long)t * cols + k0 + c8);
            } else {
                *(uint4 *)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    load(0, 0);
    g2_commit();
    for (int s = 0; s < nst; ++s) {
        const int b = s & 1;
        if (s + 1 < nst) {
            load(s + 1, b ^ 1);
            g2_commit();
            g2_wait<1>();
        } else {
            g2_wait<0>();
        }
        __syncthreads();
        {
            const int rr = tid >> 1, part = tid & 1;
            const uint4 v = Wr[b][rr][part];
            uint4 *dst = (uint4 *)(Wh + rr * G2_LD + part * 32);
            dst[0] = g3_deq8_eighth(v.x);
            dst[1] = g3_deq8_eighth(v.y);
            dst[2] = g3_deq8_eighth(v.z);
            dst[3] = g3_deq8_eighth(v.w);
            const int r = m0 + rr;
            const int k0 = s * G2_BK + part * 32;
            // the weights are q/8: fold the 8 into the group's scale
            Ss[part][rr] = r < rows ? 8.0f * scales[(long)r * ngroups + (k0 >> log2group)] : 0.0f;
        }
        __syncthreads();
        const __half *xb = Xs[b];
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            uint32_t part[2][4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) part[i][j][0] = part[i][j][1] = 0u;
#pragma unroll
            for (int kk = st * 32; kk < st * 32 + 32; kk += 16) {
                uint32_t a[2][4], bb[4][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const __half *p = Wh + (wm + mi * 16 + g) * G2_LD + kk + 2 * tig;
                    a[mi][0] = *(const uint32_t *)p;
                    a[mi][1] = *(const uint32_t *)(p + 8 * G2_LD);
                    a[mi][2] = *(const uint32_t *)(p + 8);
                    a[mi][3] = *(const uint32_t *)(p + 8 * G2_LD + 8);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const __half *p = xb + (wn + ni * 8 + g) * G2_LD + kk + 2 * tig;
                    bb[ni][0] = *(const uint32_t *)p;
                    bb[ni][1] = *(const uint32_t *)(p + 8);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) wg_mma_f16(part[mi][ni], a[mi], bb[ni]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float s0 = Ss[st][wm + mi * 16 + g], s1 = Ss[st][wm + mi * 16 + g + 8];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float2 lo = __half22float2(*reinterpret_cast<const __half2 *>(&part[mi][ni][0]));
                    const float2 hi = __half22float2(*reinterpret_cast<const __half2 *>(&part[mi][ni][1]));
                    acc[mi][ni][0] += lo.x * s0;
                    acc[mi][ni][1] += lo.y * s0;
                    acc[mi][ni][2] += hi.x * s1;
                    acc[mi][ni][3] += hi.y * s1;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = m0 + wm + mi * 16 + g + (e >> 1) * 8;
                const int t = n0 + wn + ni * 8 + 2 * tig + (e & 1);
                if (r < rows && t < n) {
                    float v = acc[mi][ni][e] * xs[t];
                    if (bias) v += bias[r];
                    out[(long)t * rows + r] = v;
                }
            }
        }
    }
}

// One 128 x 64 output tile, w4a8 form. xq: int8 [n][cols]; xa: f32 [n][cols/32].
__device__ __forceinline__ void g3_tile_i8(const void *__restrict__ wv, const float *__restrict__ scales,
                                           const signed char *__restrict__ xq, const float *__restrict__ xa,
                                           const float *__restrict__ xs, float *__restrict__ out,
                                           const float *__restrict__ bias, int rows, int cols, int n,
                                           int ngroups, int log2group, int m0, int n0) {
    __shared__ __align__(16) uint4 Wr[2][G2_BM][2];
    __shared__ __align__(16) signed char Xq[2][G2_BN * G3_LDB];
    __shared__ __align__(16) float Xa[2][G2_BN * 2];
    __shared__ __align__(16) signed char Wq[G2_BM * G3_LDB];
    __shared__ float Ss[2][G2_BM];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    const int nst = cols / G2_BK;
    const long wrow = cols >> 5;
    const long ngx = cols >> 5;

    auto load = [&](int s, int b) {
        const int k0 = s * G2_BK;
        {
            const int rr = tid >> 1, part = tid & 1, r = m0 + rr;
            if (r < rows) {
                g2_cp16(&Wr[b][rr][part], (const uint4 *)wv + (long)r * wrow + (k0 >> 5) + part);
            } else {
                Wr[b][rr][part] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            }
        }
        {   // activations: 64 tokens x 64 int8 = 4 x 16 B each, one per thread
            const int tt = tid >> 2, c16 = (tid & 3) * 16, t = n0 + tt;
            signed char *dst = &Xq[b][tt * G3_LDB + c16];
            if (t < n) {
                g2_cp16(dst, xq + (long)t * cols + k0 + c16);
            } else {
                *(uint4 *)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < G2_BN) {  // the tokens' two group scales for this stage
            const int t = n0 + tid;
            float *dst = &Xa[b][tid * 2];
            if (t < n) {
                g2_cp8(dst, xa + (long)t * ngx + s * 2);
            } else {
                dst[0] = dst[1] = 0.0f;
            }
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    load(0, 0);
    g2_commit();
    for (int s = 0; s < nst; ++s) {
        const int b = s & 1;
        if (s + 1 < nst) {
            load(s + 1, b ^ 1);
            g2_commit();
            g2_wait<1>();
        } else {
            g2_wait<0>();
        }
        __syncthreads();
        {
            const int rr = tid >> 1, part = tid & 1;
            const uint4 v = Wr[b][rr][part];
            uint4 *dst = (uint4 *)(Wq + rr * G3_LDB + part * 32);
            const uint2 d0 = g3_deq8_i8(v.x), d1 = g3_deq8_i8(v.y), d2 = g3_deq8_i8(v.z),
                        d3 = g3_deq8_i8(v.w);
            dst[0] = make_uint4(d0.x, d0.y, d1.x, d1.y);
            dst[1] = make_uint4(d2.x, d2.y, d3.x, d3.y);
            const int r = m0 + rr;
            const int k0 = s * G2_BK + part * 32;
            Ss[part][rr] = r < rows ? scales[(long)r * ngroups + (k0 >> log2group)] : 0.0f;
        }
        __syncthreads();
        const signed char *xb = Xq[b];
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            uint32_t a[2][4], bb[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const signed char *p = Wq + (wm + mi * 16 + g) * G3_LDB + st * 32 + 4 * tig;
                a[mi][0] = *(const uint32_t *)p;
                a[mi][1] = *(const uint32_t *)(p + 8 * G3_LDB);
                a[mi][2] = *(const uint32_t *)(p + 16);
                a[mi][3] = *(const uint32_t *)(p + 8 * G3_LDB + 16);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const signed char *p = xb + (wn + ni * 8 + g) * G3_LDB + st * 32 + 4 * tig;
                bb[ni][0] = *(const uint32_t *)p;
                bb[ni][1] = *(const uint32_t *)(p + 16);
            }
            float sw[2][2], sa[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                sw[mi][0] = Ss[st][wm + mi * 16 + g];
                sw[mi][1] = Ss[st][wm + mi * 16 + g + 8];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sa[ni][0] = Xa[b][(wn + ni * 8 + 2 * tig) * 2 + st];
                sa[ni][1] = Xa[b][(wn + ni * 8 + 2 * tig + 1) * 2 + st];
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    // The accumulator starts at the bits of 1.5 * 2^23, so the s32 sum lands in
                    // the float's mantissa (|sum| < 2^22): one subtract, no int->float convert.
                    int c[4];
                    wg_mma_s8_init(c, a[mi], bb[ni], 0x4B400000);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float f = __int_as_float(c[e]) - 12582912.0f;
                        acc[mi][ni][e] += f * (sw[mi][e >> 1] * sa[ni][e & 1]);
                    }
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = m0 + wm + mi * 16 + g + (e >> 1) * 8;
                const int t = n0 + wn + ni * 8 + 2 * tig + (e & 1);
                if (r < rows && t < n) {
                    float v = acc[mi][ni][e] * xs[t];
                    if (bias) v += bias[r];
                    out[(long)t * rows + r] = v;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void wg_gemm_q4v3_f16(const void *__restrict__ wv,
                                                        const float *__restrict__ scales,
                                                        const __half *__restrict__ xh,
                                                        const float *__restrict__ xs,
                                                        float *__restrict__ out,
                                                        const float *__restrict__ bias, int rows,
                                                        int cols, int n, int ngroups, int log2group) {
    g3_tile_f16(wv, scales, xh, xs, out, bias, rows, cols, n, ngroups, log2group,
                blockIdx.x * G2_BM, blockIdx.y * G2_BN);
}
__global__ __launch_bounds__(256) void wg_gemm_q4v3_i8(const void *__restrict__ wv,
                                                       const float *__restrict__ scales,
                                                       const signed char *__restrict__ xq,
                                                       const float *__restrict__ xa,
                                                       const float *__restrict__ xs,
                                                       float *__restrict__ out,
                                                       const float *__restrict__ bias, int rows,
                                                       int cols, int n, int ngroups, int log2group) {
    g3_tile_i8(wv, scales, xq, xa, xs, out, bias, rows, cols, n, ngroups, log2group,
               blockIdx.x * G2_BM, blockIdx.y * G2_BN);
}

// `WEAVER_GEMM_MODE`: unset/other = the exact form; `f16acc`; `w4a8`.
static int wg_gemm_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("WEAVER_GEMM_MODE");
        mode = !e ? 0 : !strcmp(e, "f16acc") ? 1 : !strcmp(e, "w4a8") ? 2 : 0;
        if (mode == 2 && g_sm < 80) mode = 0;  // int8 `mma` at k32 is sm_80+
    }
    return mode;
}

// int8 copies of an fp16 activation buffer, keyed by the buffer's address.
struct WgXSide {
    const void *key;
    signed char *q;
    float *a;
    size_t cap;  // elements
};
static WgXSide g_xside[16];
static WgXSide *wg_xside_find(const void *key) {
    for (auto &s : g_xside)
        if (s.key == key) return &s;
    return NULL;
}
// The buffer's side copy (made, or grown, to hold `elems` activations); NULL when it cannot.
static WgXSide *wg_xside_get(const void *key, size_t elems) {
    WgXSide *s = wg_xside_find(key);
    if (!s) {
        for (auto &c : g_xside)
            if (!c.key) {
                s = &c;
                break;
            }
        if (!s) return NULL;
        s->key = key;
        s->q = NULL;
        s->a = NULL;
        s->cap = 0;
    }
    if (s->cap < elems) {
        cudaFree(s->q);
        cudaFree(s->a);
        s->q = NULL;
        s->a = NULL;
        s->cap = 0;
        if (cudaMalloc((void **)&s->q, elems) != cudaSuccess ||
            cudaMalloc((void **)&s->a, elems / 32 * sizeof(float)) != cudaSuccess) {
            cudaFree(s->q);
            s->q = NULL;
            s->a = NULL;
            return NULL;
        }
        s->cap = elems;
    }
    return s;
}

// Every activation producer goes through here: the fp16 copy and its row scale,
// and under `w4a8` the int8 copy and its group scales.
static void wg_x_prep(int n, const float *x, __half *xh, float *xs, int cols) {
    wg_x_to_half<<<(unsigned)n, 256, 0, g_stream>>>(x, xh, xs, cols);
    if (wg_gemm_mode() == 2 && (cols % 64) == 0) {
        WgXSide *s = wg_xside_get(xh, (size_t)n * (size_t)cols);
        if (s) {
            const long groups = (long)n * (cols / 32);
            wg_x_to_i8<<<(unsigned)((groups + 7) / 8), 256, 0, g_stream>>>(xh, s->q, s->a, groups);
        }
    }
}

// Whether the second form runs (`WEAVER_GEMM_V2=0` keeps the first, for A/B).
static int wg_gemm_v2_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("WEAVER_GEMM_V2");
        on = !(e && e[0] == '0');
    }
    return on;
}

// Every 4-bit GEMM launch goes through here: the second form where the shape
// allows it, the first otherwise. Same arguments as `wg_gemm_tc<true>`.
static void wg_q4_gemm_launch(const void *wv, const float *scales, const __half *xh,
                              const float *xs, float *out, const float *bias, int rows, int cols,
                              int n, int ngroups, int log2group) {
    if (wg_gemm_v2_on() && (cols % G2_BK) == 0) {
        dim3 grid((unsigned)((rows + G2_BM - 1) / G2_BM), (unsigned)((n + G2_BN - 1) / G2_BN));
        const int mode = wg_gemm_mode();
        if (mode == 1) {
            wg_gemm_q4v3_f16<<<grid, 256, 0, g_stream>>>(wv, scales, xh, xs, out, bias, rows, cols,
                                                         n, ngroups, log2group);
            return;
        }
        if (mode == 2) {
            const WgXSide *sd = wg_xside_find(xh);
            if (sd && sd->cap >= (size_t)n * (size_t)cols) {
                wg_gemm_q4v3_i8<<<grid, 256, 0, g_stream>>>(wv, scales, sd->q, sd->a, xs, out, bias,
                                                            rows, cols, n, ngroups, log2group);
                return;
            }
        }
        wg_gemm_q4v2<<<grid, 256, 0, g_stream>>>(wv, scales, xh, xs, out, bias, rows, cols, n,
                                                 ngroups, log2group);
    } else {
        dim3 grid((unsigned)((rows + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
        wg_gemm_tc<true><<<grid, 128, 0, g_stream>>>(wv, scales, xh, xs, out, bias, rows, cols, n,
                                                     ngroups, log2group);
    }
}

// --- harness: the two forms on the same random data -------------------------
__global__ void g2_fill_u32(unsigned int *p, long n, unsigned int seed) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int x = (unsigned int)i * 2654435761u ^ seed;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    p[i] = x;
}
__global__ void g2_fill_f32(float *p, long n, unsigned int seed, float lo, float hi) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int x = (unsigned int)i * 2654435761u ^ seed;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    p[i] = lo + (hi - lo) * (float)(x >> 8) / 16777216.0f;
}

extern "C" int wg_gemm_q4_selftest(int rows, int cols, int n, int log2group, int iters,
                                   float *ms_v1, float *ms_v2, long *mismatches) {
    if (rows <= 0 || cols <= 0 || n <= 0 || cols % G2_BK || (1 << log2group) % 32) return -2;
    if (wg_streams() != 0) return -1;
    const int ngroups = (cols + (1 << log2group) - 1) >> log2group;
    const long wn = (long)rows * cols / 8, sn = (long)rows * ngroups, xn = (long)n * cols,
               on = (long)n * rows;
    unsigned int *w = NULL;
    float *s = NULL, *x = NULL, *xs = NULL, *o1 = NULL, *o2 = NULL;
    __half *xh = NULL;
    int rc = -1;
    if (cudaMalloc((void **)&w, wn * 4) || cudaMalloc((void **)&s, sn * 4) ||
        cudaMalloc((void **)&x, xn * 4) || cudaMalloc((void **)&xh, xn * 2) ||
        cudaMalloc((void **)&xs, (long)n * 4) || cudaMalloc((void **)&o1, on * 4) ||
        cudaMalloc((void **)&o2, on * 4)) {
        goto done;
    }
    g2_fill_u32<<<(unsigned)((wn + 255) / 256), 256, 0, g_stream>>>(w, wn, 0x1234u);
    g2_fill_f32<<<(unsigned)((sn + 255) / 256), 256, 0, g_stream>>>(s, sn, 0x77u, 0.001f, 0.02f);
    g2_fill_f32<<<(unsigned)((xn + 255) / 256), 256, 0, g_stream>>>(x, xn, 0x99u, -3.0f, 3.0f);
    wg_x_prep(n, x, xh, xs, cols);
    {
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);
        dim3 g1((unsigned)((rows + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
        dim3 g2((unsigned)((rows + G2_BM - 1) / G2_BM), (unsigned)((n + G2_BN - 1) / G2_BN));
        // Warm both, then time each over `iters` launches.
        wg_gemm_tc<true><<<g1, 128, 0, g_stream>>>(w, s, xh, xs, o1, NULL, rows, cols, n, ngroups,
                                                   log2group);
        wg_gemm_q4v2<<<g2, 256, 0, g_stream>>>(w, s, xh, xs, o2, NULL, rows, cols, n, ngroups,
                                               log2group);
        cudaEventRecord(e0, g_stream);
        for (int i = 0; i < iters; ++i)
            wg_gemm_tc<true><<<g1, 128, 0, g_stream>>>(w, s, xh, xs, o1, NULL, rows, cols, n,
                                                       ngroups, log2group);
        cudaEventRecord(e1, g_stream);
        for (int i = 0; i < iters; ++i)
            wg_gemm_q4v2<<<g2, 256, 0, g_stream>>>(w, s, xh, xs, o2, NULL, rows, cols, n,
                                                   ngroups, log2group);
        cudaEventRecord(e2, g_stream);
        if (cudaEventSynchronize(e2) != cudaSuccess) goto done;
        cudaEventElapsedTime(ms_v1, e0, e1);
        cudaEventElapsedTime(ms_v2, e1, e2);
        *ms_v1 /= iters;
        *ms_v2 /= iters;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaEventDestroy(e2);
    }
    {
        unsigned int *h1 = (unsigned int *)malloc(on * 4), *h2 = (unsigned int *)malloc(on * 4);
        if (h1 && h2 && cudaMemcpy(h1, o1, on * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(h2, o2, on * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
            long m = 0;
            for (long i = 0; i < on; ++i) m += h1[i] != h2[i];
            *mismatches = m;
            rc = 0;
        }
        free(h1);
        free(h2);
    }
done:
    cudaFree(w);
    cudaFree(s);
    cudaFree(x);
    cudaFree(xh);
    cudaFree(xs);
    cudaFree(o1);
    cudaFree(o2);
    return rc;
}


// Activations with the occasional outlier (the shape real hidden states have):
// uniform in [-3, 3], one in 256 scaled by 20.
__global__ void g3_fill_x(float *p, long n, unsigned int seed, int outliers) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int x = (unsigned int)i * 2654435761u ^ seed;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    float v = -3.0f + 6.0f * (float)(x >> 8) / 16777216.0f;
    if (outliers && (x & 255u) == 7u) v *= 20.0f;
    p[i] = v;
}

// The exact form against `mode` (1 f16acc, 2 w4a8) on random data. Times both,
// then scores each against an f64 reference on 400 sampled outputs:
// err[0..2] = form-2 max, mean |err| and the reference rms; err[3..4] = mode's max and mean.
extern "C" int wg_gemm_q4_selftest_mode(int rows, int cols, int n, int log2group, int iters, int mode,
                                        int outliers, float *ms_v2, float *ms_new, double *err) {
    if (rows <= 0 || cols <= 0 || n <= 0 || cols % G2_BK || (1 << log2group) % 32) return -2;
    if (mode != 1 && mode != 2) return -2;
    if (mode == 2 && g_sm < 80) return -2;  // int8 `mma` at k32: sm_80+
    if (wg_streams() != 0) return -1;
    const int ngroups = (cols + (1 << log2group) - 1) >> log2group;
    const long wn = (long)rows * cols / 8, sn = (long)rows * ngroups, xn = (long)n * cols,
               on = (long)n * rows;
    unsigned int *w = NULL;
    float *s = NULL, *x = NULL, *xs = NULL, *o1 = NULL, *o2 = NULL;
    __half *xh = NULL;
    int rc = -1;
    WgXSide *side = NULL;
    if (cudaMalloc((void **)&w, wn * 4) || cudaMalloc((void **)&s, sn * 4) ||
        cudaMalloc((void **)&x, xn * 4) || cudaMalloc((void **)&xh, xn * 2) ||
        cudaMalloc((void **)&xs, (long)n * 4) || cudaMalloc((void **)&o1, on * 4) ||
        cudaMalloc((void **)&o2, on * 4)) {
        goto done;
    }
    g2_fill_u32<<<(unsigned)((wn + 255) / 256), 256, 0, g_stream>>>(w, wn, 0x1234u);
    g2_fill_f32<<<(unsigned)((sn + 255) / 256), 256, 0, g_stream>>>(s, sn, 0x77u, 0.001f, 0.02f);
    g3_fill_x<<<(unsigned)((xn + 255) / 256), 256, 0, g_stream>>>(x, xn, 0x99u, outliers);
    wg_x_to_half<<<(unsigned)n, 256, 0, g_stream>>>(x, xh, xs, cols);
    side = wg_xside_get(xh, (size_t)xn);
    if (!side) goto done;
    {
        const long groups = (long)n * (cols / 32);
        wg_x_to_i8<<<(unsigned)((groups + 7) / 8), 256, 0, g_stream>>>(xh, side->q, side->a, groups);
    }
    {
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);
        dim3 g2((unsigned)((rows + G2_BM - 1) / G2_BM), (unsigned)((n + G2_BN - 1) / G2_BN));
        auto run_new = [&]() {
            if (mode == 1)
                wg_gemm_q4v3_f16<<<g2, 256, 0, g_stream>>>(w, s, xh, xs, o2, NULL, rows, cols, n,
                                                           ngroups, log2group);
            else
                wg_gemm_q4v3_i8<<<g2, 256, 0, g_stream>>>(w, s, side->q, side->a, xs, o2, NULL, rows,
                                                          cols, n, ngroups, log2group);
        };
        wg_gemm_q4v2<<<g2, 256, 0, g_stream>>>(w, s, xh, xs, o1, NULL, rows, cols, n, ngroups,
                                               log2group);
        run_new();
        cudaEventRecord(e0, g_stream);
        for (int i = 0; i < iters; ++i)
            wg_gemm_q4v2<<<g2, 256, 0, g_stream>>>(w, s, xh, xs, o1, NULL, rows, cols, n, ngroups,
                                                   log2group);
        cudaEventRecord(e1, g_stream);
        for (int i = 0; i < iters; ++i) run_new();
        cudaEventRecord(e2, g_stream);
        if (cudaEventSynchronize(e2) != cudaSuccess) goto done;
        cudaEventElapsedTime(ms_v2, e0, e1);
        cudaEventElapsedTime(ms_new, e1, e2);
        *ms_v2 /= iters;
        *ms_new /= iters;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaEventDestroy(e2);
    }
    {
        float *h1 = (float *)malloc(on * 4), *h2 = (float *)malloc(on * 4);
        unsigned int *hw = (unsigned int *)malloc(wn * 4);
        float *hs = (float *)malloc(sn * 4), *hx = (float *)malloc(xn * 4);
        if (h1 && h2 && hw && hs && hx && cudaMemcpy(h1, o1, on * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(h2, o2, on * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(hw, w, wn * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(hs, s, sn * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(hx, x, xn * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
            double e1m = 0, e1s = 0, e2m = 0, e2s = 0, rr = 0;
            const int ns = 400;
            unsigned long long st = 88172645463325252ull;
            for (int k = 0; k < ns; ++k) {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                const long r = (long)(st % (unsigned long long)rows);
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                const long t = (long)(st % (unsigned long long)n);
                double ref = 0;
                for (int c = 0; c < cols; ++c) {
                    const unsigned int word = hw[(long)r * (cols / 8) + c / 8];
                    const int q = (int)((word >> (4 * (c & 7))) & 0xFu) - 8;
                    ref += (double)q * hs[(long)r * ngroups + (c >> log2group)] * hx[(long)t * cols + c];
                }
                const double d1 = fabs((double)h1[t * rows + r] - ref);
                const double d2 = fabs((double)h2[t * rows + r] - ref);
                e1m = fmax(e1m, d1); e1s += d1; e2m = fmax(e2m, d2); e2s += d2; rr += ref * ref;
            }
            const double rms = sqrt(rr / ns);
            err[0] = e1m / rms; err[1] = e1s / ns / rms; err[2] = rms;
            err[3] = e2m / rms; err[4] = e2s / ns / rms;
            double dm = 0, ds = 0;
            for (long i = 0; i < on; ++i) {
                const double d = fabs((double)h1[i] - (double)h2[i]);
                dm = fmax(dm, d); ds += d;
            }
            err[5] = dm / rms; err[6] = ds / on / rms;
            rc = 0;
        }
        free(h1); free(h2); free(hw); free(hs); free(hx);
    }
done:
    cudaFree(w);
    cudaFree(s);
    cudaFree(x);
    cudaFree(xh);
    cudaFree(xs);
    cudaFree(o1);
    cudaFree(o2);
    if (side) side->key = NULL, cudaFree(side->q), cudaFree(side->a), side->q = NULL, side->a = NULL, side->cap = 0;
    return rc;
}

static __half *g_xh = NULL;
static size_t g_xhcap = 0;
static float *g_xs = NULL;
static size_t g_xscap = 0;

// Stage n input rows in one copy, convert them to fp16 on the device.
static int wg_gemm_begin(int n, int rows, int cols, const float *x_host) {
    const size_t in = (size_t)n * (size_t)cols, outn = (size_t)n * (size_t)rows;
    if (in > 0x7fffffff || outn > 0x7fffffff) return -1;
    if (wg_reserve(in, outn) != 0) return -1;
    if (g_xhcap < in) {
        if (g_xh) cudaFree(g_xh);
        g_xhcap = 0;
        if (cudaMalloc((void **)&g_xh, in * sizeof(__half)) != cudaSuccess) {
            g_xh = NULL;
            return -1;
        }
        g_xhcap = in;
    }
    if (g_xscap < (size_t)n) {
        if (g_xs) cudaFree(g_xs);
        g_xscap = 0;
        if (cudaMalloc((void **)&g_xs, (size_t)n * sizeof(float)) != cudaSuccess) {
            g_xs = NULL;
            return -1;
        }
        g_xscap = (size_t)n;
    }
    memcpy(h_x, x_host, in * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, in * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    wg_x_prep(n, g_x, g_xh, g_xs, cols);
    return 0;
}

extern "C" {

// `out[t*rows + r] = dequant(w)[r] . x[t] (+ bias[r])` for t < n, with w at 4 bits
// in VRAM (the `wg_gemv_q4` layout). `bias` is a device pointer or NULL.
int wg_gemm_q4(const void *w, const float *scales, int rows, int cols, int log2group,
               const float *x_host, int n, float *out_host, const float *bias) {
    const int group = 1 << log2group;
    if (n <= 0 || rows <= 0 || cols <= 0 || (cols & 31) != 0 || (group & 31) != 0) return -2;
    if (wg_gemm_begin(n, rows, cols, x_host) != 0) return -1;
    dim3 grid((unsigned)((rows + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_q4_gemm_launch(w, scales, g_xh, g_xs, g_out, bias, rows, cols,
                                                 n, (cols + group - 1) / group, log2group);
    return wg_finish((size_t)n * (size_t)rows, out_host);
}

// The same for a bf16 weight mirrored in VRAM.
int wg_gemm_bf16(const uint16_t *w, int rows, int cols, const float *x_host, int n,
                 float *out_host, const float *bias) {
    if (n <= 0 || rows <= 0 || cols <= 0 || (cols & 31) != 0) return -2;
    if (wg_gemm_begin(n, rows, cols, x_host) != 0) return -1;
    dim3 grid((unsigned)((rows + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_gemm_tc<false><<<grid, 128, 0, g_stream>>>(w, NULL, g_xh, g_xs, g_out, bias, rows, cols,
                                                   n, 0, 0);
    return wg_finish((size_t)n * (size_t)rows, out_host);
}

// --- fused decode attention ------------------------------------------------
//
// A decode is one query row, and on the host that row is an O(context) scan on
// one thread: ~290 ms/token at 16k across the ten full-attention layers. The KV
// is 640 MiB there, so the work is a bandwidth problem the card solves in
// milliseconds and the CPU solves in a quarter of a second.
//
// This is the whole stage: scores, softmax and the value accumulation, with no
// score array in global memory (online softmax) and nothing crossing the bus but
// the query row and the result. One warp per query head, `hd/32` values per lane
// in registers, so each position's K and V slice is read once per query head —
// the same redundancy the host scan has between heads sharing a KV head, but
// from a card cache instead of a CPU one.
//
// **Why it is split by position.** One warp per head is 16 warps on a 24-SM card,
// and the loop over positions is a dependency chain: measure a load, then a
// shuffle reduction, then an exponent, before the next iteration's address is
// even needed. At one warp per SM nothing hides that latency, and the first
// version measured *slower* than the host scan it replaced (284 ms against
// 226 ms at 18k). So positions are cut into chunks, one block per (head, chunk),
// each chunk runs the online softmax on its own, and a second kernel merges the
// partials: out = sum_c acc_c * exp(m_c - M) / sum_c l_c * exp(m_c - M). That
// turns a latency chain into ~9 independent chains per head and the stage
// becomes bandwidth-bound, which is what the card is good at.
//
// Numerics: the reference (`attn::scan_row`) runs a full softmax and sums over
// positions in a fixed order; this is online and chunked, so the two agree to
// f32 rounding (~1e-6) and not bit for bit. That is why the host path stays for
// short contexts, where it is also faster than a launch.
#define WG_ATTN_CHUNK 512

}  // extern "C" -- the decode attention kernel below is a template

// The cache's element widths, as the Rust side numbers them (`gpu::KvDevWidth`).
// The device mirror holds the cache at its own width, so a 128k context costs
// 1.06 bytes an element in VRAM at 8 bits instead of 4 at f32.
#define WG_KV_F32 0
#define WG_KV_F16 1
#define WG_KV_BF16 2
#define WG_KV_I8 3
#define WG_KV_BLOCK 32  // elements per bf16 scale at 8 bits (`attn::I8_BLOCK`)

__device__ __forceinline__ float wg_bf16_bits_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

// Element `i` of a KV buffer at width `W`, widened to f32. `sc` is the 8-bit
// cache's scale array (one bf16 per WG_KV_BLOCK elements), unused otherwise.
template <int W>
__device__ __forceinline__ float wg_kv_ld(const void *__restrict__ base,
                                          const unsigned short *__restrict__ sc, size_t i) {
    if (W == WG_KV_F32) return ((const float *)base)[i];
    if (W == WG_KV_F16) return __half2float(((const __half *)base)[i]);
    if (W == WG_KV_BF16) return wg_bf16_bits_to_f32(((const unsigned short *)base)[i]);
    return (float)((const signed char *)base)[i] * wg_bf16_bits_to_f32(sc[i / WG_KV_BLOCK]);
}

template <int W>
__global__ void wg_attn_decode_kernel(const float *__restrict__ q, const void *__restrict__ kc,
                                      const void *__restrict__ vc,
                                      const unsigned short *__restrict__ ks,
                                      const unsigned short *__restrict__ vs,
                                      float *__restrict__ part, float *__restrict__ ml, int nh,
                                      int nkv, int group, int hd, int stride, int len, int chunk,
                                      float scale) {
    const int lane = threadIdx.x & 31;
    // One block per (KV head, chunk), one warp per query head in the group. The
    // eight query heads that share a KV head then read the same K/V slice inside
    // one block, where L1 serves them; as eight separate blocks they each pulled
    // it from DRAM and the stage measured 63 ms/token instead of ~8.
    const int kvh = blockIdx.x;
    const int h = kvh * group + (threadIdx.x >> 5);
    const int nc = gridDim.y;
    const int c = blockIdx.y;
    const int t0 = c * chunk;
    const int t1 = (t0 + chunk < len) ? t0 + chunk : len;
    if (h >= nh || t0 >= t1) return;
    const float *qrow = q + (size_t)h * stride;
    const size_t kstep = (size_t)nkv * hd;

    float qv[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        qv[i] = (d < hd) ? qrow[d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m = __int_as_float(0xff800000);  // -inf
    float l = 0.0f;
    for (int t = t0; t < t1; ++t) {
        const size_t row = (size_t)t * kstep + (size_t)kvh * hd;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + 32 * i;
            if (d < hd) s += qv[i] * wg_kv_ld<W>(kc, ks, row + d);
        }
        // The tree reduce leaves the total in lane 0 only; every lane needs it,
        // or each lane tracks its own max/sum and the head comes out wrong.
        s = __shfl_sync(0xffffffffu, wg_warp_reduce(s), 0) * scale;
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn);
        const float p = __expf(s - mn);
        l = l * corr + p;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + 32 * i;
            if (d < hd) acc[i] = acc[i] * corr + p * wg_kv_ld<W>(vc, vs, row + d);
        }
        m = mn;
    }

    float *pa = part + ((size_t)h * nc + c) * hd;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        if (d < hd) pa[d] = acc[i];
    }
    if (lane == 0) {
        ml[((size_t)h * nc + c) * 2] = m;
        ml[((size_t)h * nc + c) * 2 + 1] = l;
    }
}

// ---------------------------------------------------------------------------
// The fast decode kernel: contiguous lanes, vector loads, four positions per
// step.
//
// The first kernel (above) gave each lane the strided dims `lane + 32*i`, so a
// head row cost eight scalar loads per lane, and it walked one position at a
// time with a five-step shuffle chain in between. It measured 4.7 ms per layer
// at 128k whatever the width — f16 no faster than f32, 8-bit slower — which is
// an instruction-bound kernel, not a bandwidth-bound one.
//
// Here lane `l` owns the `E = hd/32` *contiguous* dims `[l*E, l*E + E)`: one
// vector load per row per lane (16 B for an f16 row of 256, 8 B at 8 bits) and
// exactly one 8-bit scale, because `E` divides the 32-element scale block. And a
// warp scores four positions per step: four independent butterfly reductions
// interleave, and the online softmax is updated once per four positions.
//
// Numerics are the same online softmax over the same dequantized values; the
// sums are associated differently, so it agrees with the host scan to f32
// rounding as the first kernel did. Requires `hd % 32 == 0`, `hd <= 256`.
#define WG_FA_P 4

// An int8 code -> float without I2F (a quarter-rate instruction on Ada): the
// biased byte `c + 128` is dropped into the mantissa of 2^23, one PRMT, and one
// FADD takes the bias and the 2^23 back off. Exact for every code.
__device__ __forceinline__ float wg_i8_to_f32(unsigned int biased_word, int j) {
    const unsigned int sel = (unsigned int)j | (4u << 4) | (5u << 8) | (7u << 12);
    return __uint_as_float(__byte_perm(biased_word, 0x4B000000u, sel)) - 8388736.0f;
}

// For W == WG_KV_I8 the row comes back as the *codes* (unscaled) and the
// block's scale is returned: the caller folds the scale into one multiply per
// row instead of one per element.
template <int W, int E>
__device__ __forceinline__ float wg_kv_row(const void *__restrict__ base,
                                           const unsigned short *__restrict__ sc, unsigned int off,
                                           float *x) {
    if (W == WG_KV_F32) {
        const float *p = (const float *)base + off;
        if (E == 8) {
            const float4 a = *(const float4 *)p, b = *(const float4 *)(p + 4);
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
            x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        } else if (E == 4) {
            const float4 a = *(const float4 *)p;
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        } else if (E == 2) {
            const float2 a = *(const float2 *)p;
            x[0] = a.x; x[1] = a.y;
        } else {
#pragma unroll
            for (int j = 0; j < E; ++j) x[j] = p[j];
        }
    } else if (W == WG_KV_F16 || W == WG_KV_BF16) {
        const unsigned short *p = (const unsigned short *)base + off;
        unsigned int w[4];
        if (E == 8) {
            const uint4 a = *(const uint4 *)p;
            w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        } else if (E == 4) {
            const uint2 a = *(const uint2 *)p;
            w[0] = a.x; w[1] = a.y;
        } else if (E == 2) {
            w[0] = *(const unsigned int *)p;
        }
#pragma unroll
        for (int j = 0; j < E / 2; ++j) {
            if (W == WG_KV_F16) {
                const __half2 h = *reinterpret_cast<const __half2 *>(&w[j]);
                const float2 f = __half22float2(h);
                x[2 * j] = f.x;
                x[2 * j + 1] = f.y;
            } else {
                x[2 * j] = __uint_as_float(w[j] << 16);
                x[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
            }
        }
    } else {
        const signed char *p = (const signed char *)base + off;
        const float s = wg_bf16_bits_to_f32(sc[off / WG_KV_BLOCK]);
        unsigned int w[2];
        if (E == 8) {
            const uint2 a = *(const uint2 *)p;
            w[0] = a.x; w[1] = a.y;
        } else if (E == 4) {
            w[0] = *(const unsigned int *)p;
        } else if (E == 2) {
            w[0] = *(const unsigned short *)p;
        }
#pragma unroll
        for (int k = 0; k < (E + 3) / 4; ++k) w[k] ^= 0x80808080u;
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = wg_i8_to_f32(w[j >> 2], j & 3);
        return s;
    }
    return 1.0f;
}

template <int W, int E>
__global__ void wg_attn_fast_kernel(const float *__restrict__ q, const void *__restrict__ kc,
                                    const void *__restrict__ vc,
                                    const unsigned short *__restrict__ ks,
                                    const unsigned short *__restrict__ vs,
                                    float *__restrict__ part, float *__restrict__ ml, int nh,
                                    int nkv, int group, int stride, int len, int chunk,
                                    float scale) {
    const int hd = E * 32;
    const int lane = threadIdx.x & 31;
    const int kvh = blockIdx.x;
    const int h = kvh * group + (threadIdx.x >> 5);
    const int nc = gridDim.y;
    const int c = blockIdx.y;
    const int t0 = c * chunk;
    const int t1 = (t0 + chunk < len) ? t0 + chunk : len;
    if (h >= nh || t0 >= t1) return;
    const float *qrow = q + (size_t)h * stride + lane * E;
    const unsigned int kstep = (unsigned int)(nkv * hd);
    const unsigned int lane_off = (unsigned int)(kvh * hd + lane * E);

    // The scale folds into q: s = (q . k) * scale = (q * scale) . k.
    float qv[E], acc[E];
#pragma unroll
    for (int j = 0; j < E; ++j) {
        qv[j] = qrow[j] * scale;
        acc[j] = 0.0f;
    }
    float m = __int_as_float(0xff800000);  // -inf
    float l = 0.0f;
    int t = t0;
    for (; t + WG_FA_P <= t1; t += WG_FA_P) {
        float s[WG_FA_P];
#pragma unroll
        for (int i = 0; i < WG_FA_P; ++i) {
            float kx[E];
            const float ksc = wg_kv_row<W, E>(kc, ks, (unsigned int)(t + i) * kstep + lane_off, kx);
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < E; ++j) a = fmaf(qv[j], kx[j], a);
            s[i] = (W == WG_KV_I8) ? a * ksc : a;
        }
        // Four butterflies, interleaved: every lane ends with every total.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int i = 0; i < WG_FA_P; ++i) s[i] += __shfl_xor_sync(0xffffffffu, s[i], o);
        }
        float mn = m;
#pragma unroll
        for (int i = 0; i < WG_FA_P; ++i) mn = fmaxf(mn, s[i]);
        const float corr = __expf(m - mn);
        float p[WG_FA_P];
        float psum = 0.0f;
#pragma unroll
        for (int i = 0; i < WG_FA_P; ++i) {
            p[i] = __expf(s[i] - mn);
            psum += p[i];
        }
        l = l * corr + psum;
#pragma unroll
        for (int j = 0; j < E; ++j) acc[j] *= corr;
#pragma unroll
        for (int i = 0; i < WG_FA_P; ++i) {
            float vx[E];
            const float vsc = wg_kv_row<W, E>(vc, vs, (unsigned int)(t + i) * kstep + lane_off, vx);
            const float pw = (W == WG_KV_I8) ? p[i] * vsc : p[i];
#pragma unroll
            for (int j = 0; j < E; ++j) acc[j] = fmaf(pw, vx[j], acc[j]);
        }
        m = mn;
    }
    for (; t < t1; ++t) {
        float kx[E];
        const float ksc = wg_kv_row<W, E>(kc, ks, (unsigned int)t * kstep + lane_off, kx);
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < E; ++j) a = fmaf(qv[j], kx[j], a);
        if (W == WG_KV_I8) a *= ksc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        const float mn = fmaxf(m, a);
        const float corr = __expf(m - mn);
        const float pp = __expf(a - mn);
        l = l * corr + pp;
        float vx[E];
        const float vsc = wg_kv_row<W, E>(vc, vs, (unsigned int)t * kstep + lane_off, vx);
        const float pw = (W == WG_KV_I8) ? pp * vsc : pp;
#pragma unroll
        for (int j = 0; j < E; ++j) acc[j] = fmaf(pw, vx[j], acc[j] * corr);
        m = mn;
    }

    // `part[h][c][d]` is indexed by dim, whichever lane computed it, so the
    // combine kernel reads this layout unchanged.
    float *pa = part + ((size_t)h * nc + c) * hd + lane * E;
#pragma unroll
    for (int j = 0; j < E; ++j) pa[j] = acc[j];
    if (lane == 0) {
        ml[((size_t)h * nc + c) * 2] = m;
        ml[((size_t)h * nc + c) * 2 + 1] = l;
    }
}

template <int W>
static void wg_attn_fast_launch(dim3 grid, unsigned threads, const float *q, const void *kc,
                                const void *vc, const unsigned short *ks,
                                const unsigned short *vs, float *part, float *ml, int nh, int nkv,
                                int group, int hd, int stride, int len, int chunk, float scale) {
    switch (hd / 32) {
        case 8:
            wg_attn_fast_kernel<W, 8><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ks, vs, part, ml, nh, nkv, group, stride, len, chunk, scale);
            break;
        case 4:
            wg_attn_fast_kernel<W, 4><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ks, vs, part, ml, nh, nkv, group, stride, len, chunk, scale);
            break;
        case 2:
            wg_attn_fast_kernel<W, 2><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ks, vs, part, ml, nh, nkv, group, stride, len, chunk, scale);
            break;
        default:
            wg_attn_fast_kernel<W, 2><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ks, vs, part, ml, nh, nkv, group, stride, len, chunk, scale);
            break;
    }
}


// ---------------------------------------------------------------------------
// The group kernel: one warp computes every query head of a KV group.
//
// In the kernels above, the `group` query heads that share a KV head are
// `group` warps, and each of them loads *and dequantizes* the same K and V rows.
// L1 makes the loads cheap, but the conversion work is paid `group` times
// (eight on both MoE checkpoints) and it is what kept the 8-bit cache at
// ~90 GB/s.
//
// Here a warp owns a slice of positions and *all* `G` heads: each row is loaded
// and widened once, then dotted against `G` query rows held in registers; the
// `G` butterflies interleave (independent, so the scheduler has work while a
// shuffle is in flight), and each head keeps its own online softmax. The next
// position's raw K/V words are fetched before the current one is computed, so
// a warp always has a row in flight. Partials go out per (head, warp-slice), in
// the same `part`/`ml` layout the combine kernel already reads.
//
// Requires hd in {64, 128, 256} and group <= 8; anything else takes the fast
// kernel above.
#define WG_GQ_WARPS 4

struct WgRaw {
    uint4 a, b;
    unsigned short s;
};

template <int W, int E>
__device__ __forceinline__ void wg_raw_ld(const void *__restrict__ base,
                                          const unsigned short *__restrict__ sc,
                                          unsigned int off, WgRaw &r) {
    if (W == WG_KV_F32) {
        const float *p = (const float *)base + off;
        if (E == 8) {
            r.a = *(const uint4 *)p;
            r.b = *(const uint4 *)(p + 4);
        } else if (E == 4) {
            r.a = *(const uint4 *)p;
        } else {
            const uint2 v = *(const uint2 *)p;
            r.a.x = v.x; r.a.y = v.y;
        }
    } else if (W == WG_KV_F16 || W == WG_KV_BF16) {
        const unsigned short *p = (const unsigned short *)base + off;
        if (E == 8) {
            r.a = *(const uint4 *)p;
        } else if (E == 4) {
            const uint2 v = *(const uint2 *)p;
            r.a.x = v.x; r.a.y = v.y;
        } else {
            r.a.x = *(const unsigned int *)p;
        }
    } else {
        const signed char *p = (const signed char *)base + off;
        if (E == 8) {
            const uint2 v = *(const uint2 *)p;
            r.a.x = v.x; r.a.y = v.y;
        } else if (E == 4) {
            r.a.x = *(const unsigned int *)p;
        } else {
            r.a.x = *(const unsigned short *)p;
        }
        r.s = sc[off / WG_KV_BLOCK];
    }
}

// Widen a raw row; returns the 8-bit scale (1 otherwise), which the caller
// applies once per row.
template <int W, int E>
__device__ __forceinline__ float wg_raw_dec(const WgRaw &r, float *x) {
    const unsigned int w[8] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w};
    if (W == WG_KV_F32) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = __uint_as_float(w[j]);
        return 1.0f;
    } else if (W == WG_KV_F16) {
#pragma unroll
        for (int j = 0; j < E / 2; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&w[j]));
            x[2 * j] = f.x;
            x[2 * j + 1] = f.y;
        }
        return 1.0f;
    } else if (W == WG_KV_BF16) {
#pragma unroll
        for (int j = 0; j < E / 2; ++j) {
            x[2 * j] = __uint_as_float(w[j] << 16);
            x[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
        return 1.0f;
    } else {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = wg_i8_to_f32(w[j >> 2] ^ 0x80808080u, j & 3);
        return wg_bf16_bits_to_f32(r.s);
    }
}

template <int W, int E, int G>
__global__ __launch_bounds__(32 * WG_GQ_WARPS) void wg_attn_group_kernel(
    const float *__restrict__ q, const void *__restrict__ kc, const void *__restrict__ vc,
    const unsigned short *__restrict__ ks, const unsigned short *__restrict__ vs,
    float *__restrict__ part, float *__restrict__ ml, int nkv, int group, int stride, int len,
    int slice, int nslices, float scale) {
    const int hd = E * 32;
    const int lane = threadIdx.x & 31;
    const int kvh = blockIdx.x;
    const int sl = blockIdx.y * WG_GQ_WARPS + (threadIdx.x >> 5);
    if (sl >= nslices) return;
    const int t0 = sl * slice;
    const int t1 = (t0 + slice < len) ? t0 + slice : len;
    const unsigned int kstep = (unsigned int)(nkv * hd);
    const unsigned int lane_off = (unsigned int)(kvh * hd + lane * E);

    float qv[G][E], acc[G][E], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float *qrow = q + (size_t)(kvh * group + (g < group ? g : 0)) * stride + lane * E;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            qv[g][j] = (g < group) ? qrow[j] * scale : 0.0f;
            acc[g][j] = 0.0f;
        }
        m[g] = __int_as_float(0xff800000);
        l[g] = 0.0f;
    }

    WgRaw kr = {}, vr = {};
    if (t0 < t1) {
        wg_raw_ld<W, E>(kc, ks, (unsigned int)t0 * kstep + lane_off, kr);
        wg_raw_ld<W, E>(vc, vs, (unsigned int)t0 * kstep + lane_off, vr);
    }
    for (int t = t0; t < t1; ++t) {
        float kx[E], vx[E];
        const float ksc = wg_raw_dec<W, E>(kr, kx);
        const float vsc = wg_raw_dec<W, E>(vr, vx);
        if (t + 1 < t1) {
            wg_raw_ld<W, E>(kc, ks, (unsigned int)(t + 1) * kstep + lane_off, kr);
            wg_raw_ld<W, E>(vc, vs, (unsigned int)(t + 1) * kstep + lane_off, vr);
        }
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < E; ++j) a = fmaf(qv[g][j], kx[j], a);
            // The 8-bit scale is per 32 dims, i.e. per four lanes: it has to be
            // applied to this lane's partial *before* the lanes are summed.
            s[g] = a * ksc;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] += __shfl_xor_sync(0xffffffffu, s[g], o);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sg = s[g];
            const float mn = fmaxf(m[g], sg);
            const float corr = __expf(m[g] - mn);
            const float p = __expf(sg - mn);
            l[g] = l[g] * corr + p;
            m[g] = mn;
            const float pw = p * vsc;
#pragma unroll
            for (int j = 0; j < E; ++j) acc[g][j] = fmaf(pw, vx[j], acc[g][j] * corr);
        }
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= group) break;
        const int h = kvh * group + g;
        float *pa = part + ((size_t)h * nslices + sl) * hd + lane * E;
#pragma unroll
        for (int j = 0; j < E; ++j) pa[j] = acc[g][j];
        if (lane == 0) {
            ml[((size_t)h * nslices + sl) * 2] = m[g];
            ml[((size_t)h * nslices + sl) * 2 + 1] = l[g];
        }
    }
}

template <int W, int E>
static void wg_attn_group_launch_e(dim3 grid, const float *q, const void *kc, const void *vc,
                                   const unsigned short *ks, const unsigned short *vs, float *part,
                                   float *ml, int nkv, int group, int stride, int len, int slice,
                                   int nslices, float scale) {
    const unsigned threads = 32 * WG_GQ_WARPS;
    if (group <= 4) {
        wg_attn_group_kernel<W, E, 4><<<grid, threads, 0, g_stream>>>(
            q, kc, vc, ks, vs, part, ml, nkv, group, stride, len, slice, nslices, scale);
    } else {
        wg_attn_group_kernel<W, E, 8><<<grid, threads, 0, g_stream>>>(
            q, kc, vc, ks, vs, part, ml, nkv, group, stride, len, slice, nslices, scale);
    }
}

template <int W>
static void wg_attn_group_launch(dim3 grid, const float *q, const void *kc, const void *vc,
                                 const unsigned short *ks, const unsigned short *vs, float *part,
                                 float *ml, int nkv, int group, int hd, int stride, int len,
                                 int slice, int nslices, float scale, int nq = 1, int qrs = 0,
                                 size_t pstride = 0, size_t mstride = 0) {
    switch (hd / 32) {
        case 8:
            wg_attn_group_launch_e<W, 8>(grid, q, kc, vc, ks, vs, part, ml, nkv, group, stride,
                                         len, slice, nslices, scale);
            break;
        case 4:
            wg_attn_group_launch_e<W, 4>(grid, q, kc, vc, ks, vs, part, ml, nkv, group, stride,
                                         len, slice, nslices, scale);
            break;
        default:
            wg_attn_group_launch_e<W, 2>(grid, q, kc, vc, ks, vs, part, ml, nkv, group, stride,
                                         len, slice, nslices, scale);
            break;
    }
}


// ---------------------------------------------------------------------------
// The tensor-core 8-bit decode kernel.
//
// The group kernel above spent ~400 instructions per position per warp: an
// online-softmax update and an accumulator rescale at *every* position, eight
// five-step butterflies for the eight dot products, and the dequantization —
// 212 registers, eight warps an SM, 113 GB/s at 128k. This one moves the dot
// products onto the tensor cores and the softmax onto tiles:
//
// * QK is `mma.m16n8k16` with M = 16 positions, N = 8 query heads (exactly a
//   GQA group, no padding) and K = the head dims. A dot product does not care
//   in which order its terms are summed, so the "k" slots of the fragments can
//   be any permutation of the real dims as long as A (keys) and B (queries) use
//   the same one: thread (g, tig) takes the 8 contiguous key bytes
//   `[32b + 8 tig, +8)` of rows g and g+8 for block b, which lands straight in
//   its A registers from one 8-byte load per row — no shared memory, no
//   ldmatrix. Codes enter as f16 *exactly* (|c| <= 127; one PRMT + one HSUB2 a
//   pair); each 32-dim block is its own pair of MMAs into a scratch fragment
//   that is scaled by that block's per-position scale in f32. The query is
//   split hi + lo across two f16 MMAs, so the product keeps ~22 bits of q:
//   the same numerics as the f32 kernels, not f16's.
// * The softmax runs once per 16-position tile: the tile max per head is three
//   shuffles over the lanes holding that head, one exp per element, one
//   rescale of the accumulators per tile instead of per position.
// * PV stays on the FMA pipes, with each lane owning `hd/32` dims for all 8
//   heads; the tile's probabilities reach every lane through 512 bytes of
//   shared memory per warp (broadcast reads).
//
// Requires an 8-bit cache, hd in {64, 128, 256} and group <= 8.
#define WG_TC_WARPS 4

// Bytes j, j+1 of a biased word (byte ^ 0x80) -> an f16 pair holding the two
// signed codes, exactly: 0x64XX is 1024 + XX in f16, and 1024 + 128 comes off.
__device__ __forceinline__ uint32_t wg_i8x2_h2(unsigned int biased, int j) {
    const unsigned int sel = (unsigned int)j | (4u << 4) | ((unsigned int)(j + 1) << 8) | (5u << 12);
    const unsigned int h = __byte_perm(biased, 0x64646464u, sel);
    __half2 v = __hsub2(*reinterpret_cast<const __half2 *>(&h), __float2half2_rn(1152.0f));
    return *reinterpret_cast<uint32_t *>(&v);
}

__device__ __forceinline__ uint32_t wg_h2pack(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t *>(&h);
}

template <int NB>
__device__ __forceinline__ void wg_ld_bytes(const signed char *p, unsigned int *w) {
    if (NB == 8) {
        const uint2 v = *(const uint2 *)p;
        w[0] = v.x;
        w[1] = v.y;
    } else if (NB == 4) {
        w[0] = *(const unsigned int *)p;
    } else {
        w[0] = *(const unsigned short *)p;
    }
}

template <int NB>
__global__ __launch_bounds__(32 * WG_TC_WARPS, 3) void wg_attn_tc_i8_kernel(
    const float *__restrict__ q, const signed char *__restrict__ kc,
    const signed char *__restrict__ vc, const unsigned short *__restrict__ ks,
    const unsigned short *__restrict__ vs, float *__restrict__ part, float *__restrict__ ml,
    int nkv, int group, int stride, int len, int slice, int nslices, float scale, int nq, int qrs,
    size_t pstride, size_t mstride) {
    // `nq` query rows share one pass over the KV (the verify rows of a block):
    // MMA column c is head c % group of row c / group, row r attends to the first
    // `len + r` positions. Each column is its own dot product, softmax and
    // accumulator, so a column's result is bit-identical to a one-row launch of
    // that row with the same slicing. `len` is row 0's.
    constexpr int HD = NB * 32;
    __shared__ __align__(16) float Psh[WG_TC_WARPS][16][8];
    __shared__ __align__(16) float Csh[WG_TC_WARPS][8];
    // The query fragments live here rather than in registers: 8 * NB words a
    // thread, read once per 16-position tile, and the 64 registers they free
    // (at hd 256) hold the tile's V rows in flight instead. Every warp of a
    // block serves the same KV head, so the fragments are the same for all of
    // them: one copy a block (8 KB at hd 256, not 32), which with
    // `__launch_bounds__(.., 3)` lets three blocks share an SM. Each lane only
    // reads the slots it wrote itself, so no barrier is needed; the other
    // warps' writes of the same values are benign.
    __shared__ uint32_t Qsh[NB * 8][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int kvh = blockIdx.x;
    const int sl = blockIdx.y * WG_TC_WARPS + warp;
    if (sl >= nslices) return;
    const int t0 = sl * slice;
    const int lenmax = len + nq - 1;
    const int t1 = (t0 + slice < lenmax) ? t0 + slice : lenmax;
    // Per column (heads 2tig and 2tig+1): where its row stops.
    const int rc0 = min((2 * tig) / group, nq - 1), rc1 = min((2 * tig + 1) / group, nq - 1);
    const int e0 = (t0 + slice < len + rc0) ? t0 + slice : len + rc0;
    const int e1 = (t0 + slice < len + rc1) ? t0 + slice : len + rc1;
    float(*P)[8] = Psh[warp];
    float *C = Csh[warp];
    const unsigned int rowb = (unsigned int)(nkv * HD);  // bytes per position (codes)
    const unsigned int rows = (unsigned int)(nkv * NB);  // scales per position

    // Query fragments, hi and lo halves: B[k][n = head g], k slots permuted as
    // the keys' are (block b, thread tig -> dims 32b + 8 tig + 0..7).
    uint32_t(*Q)[32] = Qsh;
    {
        const bool real = g < group * nq;
        const int gg = real ? g : 0;
        const float *qrow = q + (size_t)(gg / group) * qrs + (size_t)(kvh * group + gg % group) * stride;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float x[8], lo[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                x[j] = real ? qrow[32 * b + 8 * tig + j] * scale : 0.0f;
                lo[j] = x[j] - __half2float(__float2half_rn(x[j]));
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                Q[b * 8 + s * 4 + 0][lane] = wg_h2pack(x[4 * s], x[4 * s + 1]);
                Q[b * 8 + s * 4 + 1][lane] = wg_h2pack(x[4 * s + 2], x[4 * s + 3]);
                Q[b * 8 + s * 4 + 2][lane] = wg_h2pack(lo[4 * s], lo[4 * s + 1]);
                Q[b * 8 + s * 4 + 3][lane] = wg_h2pack(lo[4 * s + 2], lo[4 * s + 3]);
            }
        }
    }

    float m0 = __int_as_float(0xff800000), m1 = m0, l0 = 0.0f, l1 = 0.0f;  // heads 2tig, 2tig+1
    float acc[8][NB];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int j = 0; j < NB; ++j) acc[h][j] = 0.0f;

    const unsigned int kofs = (unsigned int)(kvh * HD + 8 * tig);
    const unsigned int vofs = (unsigned int)(kvh * HD + lane * NB);
    const int vblk = (lane * NB) / 32;

    for (int t = t0; t < t1; t += 16) {
        const int pa = t + g, pb = t + g + 8;
        const bool va = pa < t1, vb = pb < t1;
        const unsigned int ra = (unsigned int)(va ? pa : t), rb = (unsigned int)(vb ? pb : t);
        const signed char *ka = kc + ra * rowb + kofs;
        const signed char *kb = kc + rb * rowb + kofs;
        const unsigned short *sa = ks + ra * rows + kvh * NB;
        const unsigned short *sb = ks + rb * rows + kvh * NB;
        // The tile's V rows and scales go out with its K rows, so the two
        // DRAM latencies overlap instead of following one another.
        const int nrow = (t1 - t < 16) ? t1 - t : 16;
        unsigned int vw[16][2];
        unsigned short vsb[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned int r = (unsigned int)(t + (i < nrow ? i : 0));
            vw[i][1] = 0u;
            wg_ld_bytes<NB>(vc + r * rowb + vofs, vw[i]);
            vsb[i] = vs[r * rows + kvh * NB + vblk];
        }
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint2 wa = *(const uint2 *)(ka + 32 * b);
            const uint2 wb = *(const uint2 *)(kb + 32 * b);
            const unsigned int xa = wa.x ^ 0x80808080u, ya = wa.y ^ 0x80808080u;
            const unsigned int xb = wb.x ^ 0x80808080u, yb = wb.y ^ 0x80808080u;
            const uint32_t A0[4] = {wg_i8x2_h2(xa, 0), wg_i8x2_h2(xb, 0), wg_i8x2_h2(xa, 2),
                                    wg_i8x2_h2(xb, 2)};
            const uint32_t A1[4] = {wg_i8x2_h2(ya, 0), wg_i8x2_h2(yb, 0), wg_i8x2_h2(ya, 2),
                                    wg_i8x2_h2(yb, 2)};
            const uint32_t h0[2] = {Q[b * 8 + 0][lane], Q[b * 8 + 1][lane]};
            const uint32_t q0[2] = {Q[b * 8 + 2][lane], Q[b * 8 + 3][lane]};
            const uint32_t h1[2] = {Q[b * 8 + 4][lane], Q[b * 8 + 5][lane]};
            const uint32_t q1[2] = {Q[b * 8 + 6][lane], Q[b * 8 + 7][lane]};
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wg_mma16816(tmp, A0, h0);
            wg_mma16816(tmp, A1, h1);
            wg_mma16816(tmp, A0, q0);
            wg_mma16816(tmp, A1, q1);
            const float sca = wg_bf16_bits_to_f32(sa[b]);
            const float scb = wg_bf16_bits_to_f32(sb[b]);
            s[0] = fmaf(tmp[0], sca, s[0]);
            s[1] = fmaf(tmp[1], sca, s[1]);
            s[2] = fmaf(tmp[2], scb, s[2]);
            s[3] = fmaf(tmp[3], scb, s[3]);
        }
        const float ninf = __int_as_float(0xff800000);
        if (!va || pa >= e0) s[0] = ninf;
        if (!va || pa >= e1) s[1] = ninf;
        if (!vb || pb >= e0) s[2] = ninf;
        if (!vb || pb >= e1) s[3] = ninf;
        // Tile max per head: rows g and g+8 here, the other g over xor 4/8/16.
        float x0 = fmaxf(s[0], s[2]), x1 = fmaxf(s[1], s[3]);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
        }
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float c0 = __expf(m0 - n0), c1 = __expf(m1 - n1);
        const float p0 = __expf(s[0] - n0), p1 = __expf(s[1] - n1);
        const float p2 = __expf(s[2] - n0), p3 = __expf(s[3] - n1);
        float u0 = p0 + p2, u1 = p1 + p3;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            u0 += __shfl_xor_sync(0xffffffffu, u0, o);
            u1 += __shfl_xor_sync(0xffffffffu, u1, o);
        }
        l0 = l0 * c0 + u0;
        l1 = l1 * c1 + u1;
        m0 = n0;
        m1 = n1;
        P[g][2 * tig] = p0;
        P[g][2 * tig + 1] = p1;
        P[g + 8][2 * tig] = p2;
        P[g + 8][2 * tig + 1] = p3;
        if (g == 0) {
            C[2 * tig] = c0;
            C[2 * tig + 1] = c1;
        }
        __syncwarp();
        {
            const float4 ca = *(const float4 *)&C[0], cb = *(const float4 *)&C[4];
            const float cr[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
#pragma unroll
            for (int h = 0; h < 8; ++h)
#pragma unroll
                for (int j = 0; j < NB; ++j) acc[h][j] *= cr[h];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < nrow) {
                const float vsc = wg_bf16_bits_to_f32(vsb[i]);
                float v[NB];
#pragma unroll
                for (int j = 0; j < NB; ++j) v[j] = wg_i8_to_f32(vw[i][j >> 2] ^ 0x80808080u, j & 3);
                const float4 pa4 = *(const float4 *)&P[i][0], pb4 = *(const float4 *)&P[i][4];
                const float pr[8] = {pa4.x, pa4.y, pa4.z, pa4.w, pb4.x, pb4.y, pb4.z, pb4.w};
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float pw = pr[h] * vsc;
#pragma unroll
                    for (int j = 0; j < NB; ++j) acc[h][j] = fmaf(pw, v[j], acc[h][j]);
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h >= group * nq) break;
        float *pa = part + (size_t)(h / group) * pstride +
                    ((size_t)(kvh * group + h % group) * nslices + sl) * HD + lane * NB;
#pragma unroll
        for (int j = 0; j < NB; ++j) pa[j] = acc[h][j];
    }
    if (g == 0) {
        const int h0 = 2 * tig, h1 = 2 * tig + 1;
        if (h0 < group * nq) {
            float *o = ml + (size_t)(h0 / group) * mstride + ((size_t)(kvh * group + h0 % group) * nslices + sl) * 2;
            o[0] = m0;
            o[1] = l0;
        }
        if (h1 < group * nq) {
            float *o = ml + (size_t)(h1 / group) * mstride + ((size_t)(kvh * group + h1 % group) * nslices + sl) * 2;
            o[0] = m1;
            o[1] = l1;
        }
    }
}

static void wg_attn_tc_i8_launch(dim3 grid, const float *q, const void *kc, const void *vc,
                                 const unsigned short *ks, const unsigned short *vs, float *part,
                                 float *ml, int nkv, int group, int hd, int stride, int len,
                                 int slice, int nslices, float scale, int nq = 1, int qrs = 0,
                                 size_t pstride = 0, size_t mstride = 0) {
    const unsigned threads = 32 * WG_TC_WARPS;
    const signed char *k = (const signed char *)kc, *v = (const signed char *)vc;
    switch (hd / 32) {
        case 8:
            wg_attn_tc_i8_kernel<8><<<grid, threads, 0, g_stream>>>(
                q, k, v, ks, vs, part, ml, nkv, group, stride, len, slice, nslices, scale, nq, qrs, pstride, mstride);
            break;
        case 4:
            wg_attn_tc_i8_kernel<4><<<grid, threads, 0, g_stream>>>(
                q, k, v, ks, vs, part, ml, nkv, group, stride, len, slice, nslices, scale, nq, qrs, pstride, mstride);
            break;
        default:
            wg_attn_tc_i8_kernel<2><<<grid, threads, 0, g_stream>>>(
                q, k, v, ks, vs, part, ml, nkv, group, stride, len, slice, nslices, scale, nq, qrs, pstride, mstride);
            break;
    }
}


__global__ void wg_attn_combine_kernel(const float *__restrict__ part,
                                       const float *__restrict__ ml,
                                       const float *__restrict__ q, float *__restrict__ out,
                                       int nh, int hd, int stride, int nc, int gated, int cs) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    if (h >= nh) return;
    // `cs`: slices between two heads in `part`/`ml` (`nc` of them are this row's).
    float top = __int_as_float(0xff800000);
    for (int c = 0; c < nc; ++c) top = fmaxf(top, ml[((size_t)h * cs + c) * 2]);
    float lsum = 0.0f;
    for (int c = 0; c < nc; ++c) {
        lsum += ml[((size_t)h * cs + c) * 2 + 1] * __expf(ml[((size_t)h * cs + c) * 2] - top);
    }
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const float w = __expf(ml[((size_t)h * cs + c) * 2] - top);
        const float *pa = part + ((size_t)h * cs + c) * hd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + 32 * i;
            if (d < hd) acc[i] += w * pa[d];
        }
    }
    const float inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
    const float *qrow = q + (size_t)h * stride;
    float *orow = out + (size_t)h * hd;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        if (d < hd) {
            float o = acc[i] * inv;
            if (gated) o *= 1.0f / (1.0f + __expf(-qrow[hd + d]));
            orow[d] = o;
        }
    }
}

// f32 rows already on the card -> the cache's width, written at `dst` (and, at
// 8 bits, the scales at `sdst`). This is how a prefill that computed K/V on the
// device appends them without a round trip through the host, and it is the
// host's arithmetic exactly:
//
// * f16: round-to-nearest-even (`__float2half_rn`), as `math::f32_to_f16`;
// * bf16: the same integer rounding `math::f32_to_bf16` does, NaN included;
// * i8: `attn::quantize_i8_block` — max|x| over 32 lanes, `m / 127.0f` (IEEE
//   division: this file is built without fast-math), the scale rounded *up* to
//   bf16, then `roundf(x / scale)` (ties away from zero, as Rust's `round`)
//   clamped to +-127.
//
// One warp per block of 32 elements; `n` must be a multiple of 32 at 8 bits.
__global__ void wg_kv_store_kernel(const float *__restrict__ src, void *__restrict__ dst,
                                   unsigned short *__restrict__ sdst, size_t n, int width,
                                   int rotate) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t i = warp * 32 + lane;
    if (warp * 32 >= n) return;
    float x = (i < n) ? src[i] : 0.0f;
    if (rotate) {
        // `attn::hadamard32`, stage for stage: the lower lane of each pair adds,
        // the upper one subtracts its own value from the lower's.
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            const float p = __shfl_xor_sync(0xffffffffu, x, h);
            x = (lane & h) ? __fsub_rn(p, x) : __fadd_rn(x, p);
        }
    }
    if (width == WG_KV_F32) {
        if (i < n) ((float *)dst)[i] = x;
    } else if (width == WG_KV_F16) {
        if (i < n) ((__half *)dst)[i] = __float2half_rn(x);
    } else if (width == WG_KV_BF16) {
        if (i < n) {
            const unsigned int b = __float_as_uint(x);
            unsigned short o;
            if (isnan(x)) {
                o = (unsigned short)((b >> 16) | 0x0040u);
            } else {
                o = (unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
            }
            ((unsigned short *)dst)[i] = o;
        }
    } else {
        float m = fabsf(x);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        const unsigned int sb32 = __float_as_uint(__fdiv_rn(m, 127.0f));
        unsigned int sbits = sb32 >> 16;
        if (sb32 & 0xffffu) sbits = (sbits + 1u) & 0xffffu;
        const float sc = __uint_as_float(sbits << 16);
        signed char qv = 0;
        unsigned short stored = (unsigned short)sbits;
        if (sc == 0.0f || !isfinite(sc)) {
            stored = 0;
        } else {
            float r = roundf(__fdiv_rn(x, sc));
            r = fminf(fmaxf(r, -127.0f), 127.0f);
            qv = (signed char)(int)r;
        }
        if (i < n) ((signed char *)dst)[i] = qv;
        if (lane == 0) sdst[warp] = stored;
    }
}

__global__ void wg_rotq_kernel(float *__restrict__ q, int nh, int stride, int hd) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    const int per = hd / 32;
    if (warp >= nh * per) return;
    const int h = warp / per, blk = warp % per;
    float *p = q + (size_t)h * stride + blk * 32;
    float x = p[lane];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? __fsub_rn(o, x) : __fadd_rn(x, o);
    }
    p[lane] = x * (1.0f / 32.0f);
}

// Partial-softmax scratch: nh * chunks * (hd + 2) floats, grown on demand.
static float *g_attn_part = NULL;
static size_t g_attn_cap = 0;

static int wg_attn_reserve(size_t n) {
    if (g_attn_cap >= n) return 0;
    if (g_attn_part) cudaFree(g_attn_part);
    g_attn_part = NULL;
    g_attn_cap = 0;
    if (cudaMalloc((void **)&g_attn_part, n * sizeof(float)) != cudaSuccess) {
        g_attn_part = NULL;
        return -1;
    }
    g_attn_cap = n;
    return 0;
}

// Which decode kernel: 2 = group (one warp per KV group, the default), 1 = fast
// (one warp per query head, contiguous lanes), 0 = the original strided one.
// A shape a kernel does not cover falls to the next one down. Settable so the
// three can be A/B'd in one binary.
//
// Most slices a long row is split into: more slices is more warps on the card,
// and more partials to combine. `WEAVER_ATTN_MAXSL` overrides both defaults.
// The tensor-core kernel measured best at 128 at 128k (6.4-7.3 ms/token for the
// 35B's ten layers against 8.3-9.0 at 512): 128 slices x 2 KV heads is one
// resident wave at its 12 warps an SM, and the combine reads a quarter as much.
static int wg_attn_maxsl(int dflt) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("WEAVER_ATTN_MAXSL");
        v = (e && atoi(e) > 0) ? atoi(e) : 0;
    }
    return v > 0 ? v : dflt;
}

static int g_attn_fast = 2;  // 4 = tensor-core 8-bit kernel, forced

// How the tensor-core kernel cuts a row of `len` positions: slices of 256 until
// that would be more than the cap, then `ceil(len / cap)` rounded up to a tile.
// The cut depends on `len` only through a slow staircase, so the rows of one
// verification block (consecutive lengths) almost always share it, which is
// what lets them share one pass over the KV (`wg_d_attn_mq`).
static void wg_tc_slicing(int len, int *slice, int *nsl) {
    const int cap = wg_attn_maxsl(128);
    int n = (len + 255) / 256;
    int sl = 256;
    if (n > cap) {
        sl = (len + cap - 1) / cap;
        sl = (sl + 15) & ~15;
    }
    *slice = sl;
    *nsl = (len + sl - 1) / sl;
}

// Chunks per head. More chunks is more parallelism (the card has 24 SMs and a
// 128k row with 64 chunks of 2048 left most of them waiting on one long chain
// each); fewer is less combine work. 512 positions a chunk up to 128 chunks.
#define WG_ATTN_MAX_CHUNKS 128

extern "C" {

// The decode attention on device pointers: `q` (`nh` rows of `stride`) and
// `out` (`nh * hd`) are in VRAM. Enqueue only, on the compute stream. Shared by
// `wg_attn_decode` (host rows, staged) and `wg_d_attn` (device-resident decode).
static int wg_attn_launch(const float *q, const void *kc, const void *vc, const void *ks,
                          const void *vs, int width, int len, int nh, int nkv, int group, int hd,
                          int stride, float scale, int gated, float *out) {
    if (len <= 0 || nh <= 0 || nkv <= 0 || group <= 0 || nh != nkv * group) return -2;
    if (hd <= 0 || hd > 256 || stride < hd || group > 32) return -2;
    if (width < WG_KV_F32 || width > WG_KV_I8) return -2;
    if (width == WG_KV_I8 && (hd % WG_KV_BLOCK != 0 || !ks || !vs)) return -2;
    int nchunks = (len + WG_ATTN_CHUNK - 1) / WG_ATTN_CHUNK;
    if (nchunks > WG_ATTN_MAX_CHUNKS) nchunks = WG_ATTN_MAX_CHUNKS;
    int chunk = (len + nchunks - 1) / nchunks;
    nchunks = (len + chunk - 1) / chunk;
    const size_t accs = (size_t)nh * (size_t)nchunks * (size_t)hd;
    if (wg_attn_reserve(accs + (size_t)nh * (size_t)nchunks * 2) != 0) return -1;
    float *part = g_attn_part;
    float *ml = g_attn_part + accs;

    dim3 grid((unsigned)nkv, (unsigned)nchunks);
    const unsigned threads = (unsigned)(32 * group);
    const unsigned short *ksp = (const unsigned short *)ks;
    const unsigned short *vsp = (const unsigned short *)vs;
    const bool hd_ok = (hd == 64 || hd == 128 || hd == 256);
    // The group kernel pays for its larger register tile with occupancy, which
    // only an 8-bit cache earns back (its conversions are what it saves): at
    // 128k on the 35B shape it measured 11.7 ms/token against the fast kernel's
    // 15.8 at 8 bits, but 17.6 against 15.6 at f16. So 8-bit only, unless forced
    // (mode 3).
    // The tensor-core kernel takes an 8-bit cache by default (mode 2) or when
    // forced (mode 4); mode 3 forces the group kernel for A/B.
    if ((g_attn_fast == 2 || g_attn_fast == 4) && width == WG_KV_I8 && hd_ok && group <= 8) {
        int slice, nsl;
        wg_tc_slicing(len, &slice, &nsl);
        const size_t gaccs = (size_t)nh * (size_t)nsl * (size_t)hd;
        if (wg_attn_reserve(gaccs + (size_t)nh * (size_t)nsl * 2) != 0) return -1;
        part = g_attn_part;
        ml = g_attn_part + gaccs;
        dim3 tgrid((unsigned)nkv, (unsigned)((nsl + WG_TC_WARPS - 1) / WG_TC_WARPS));
        wg_attn_tc_i8_launch(tgrid, q, kc, vc, ksp, vsp, part, ml, nkv, group, hd, stride, len,
                             slice, nsl, scale);
        nchunks = nsl;
    } else if (((g_attn_fast == 2 && width == WG_KV_I8) || g_attn_fast == 3) && hd_ok && group <= 8) {
        // Slices of 256 positions, at most 512 of them: enough warps to cover
        // the card's latency at 128k, few enough that the combine stays small.
        int nsl = (len + 255) / 256;
        if (nsl > wg_attn_maxsl(512)) nsl = wg_attn_maxsl(512);
        const int slice = (len + nsl - 1) / nsl;
        nsl = (len + slice - 1) / slice;
        const size_t gaccs = (size_t)nh * (size_t)nsl * (size_t)hd;
        if (wg_attn_reserve(gaccs + (size_t)nh * (size_t)nsl * 2) != 0) return -1;
        part = g_attn_part;
        ml = g_attn_part + gaccs;
        dim3 ggrid((unsigned)nkv, (unsigned)((nsl + WG_GQ_WARPS - 1) / WG_GQ_WARPS));
        switch (width) {
            case WG_KV_F32:
                wg_attn_group_launch<WG_KV_F32>(ggrid, q, kc, vc, ksp, vsp, part, ml, nkv, group, hd,
                                                stride, len, slice, nsl, scale);
                break;
            case WG_KV_F16:
                wg_attn_group_launch<WG_KV_F16>(ggrid, q, kc, vc, ksp, vsp, part, ml, nkv, group, hd,
                                                stride, len, slice, nsl, scale);
                break;
            case WG_KV_BF16:
                wg_attn_group_launch<WG_KV_BF16>(ggrid, q, kc, vc, ksp, vsp, part, ml, nkv, group,
                                                 hd, stride, len, slice, nsl, scale);
                break;
            default:
                wg_attn_group_launch<WG_KV_I8>(ggrid, q, kc, vc, ksp, vsp, part, ml, nkv, group, hd,
                                               stride, len, slice, nsl, scale);
                break;
        }
        nchunks = nsl;
    } else if (g_attn_fast >= 1 && hd_ok) {
        switch (width) {
            case WG_KV_F32:
                wg_attn_fast_launch<WG_KV_F32>(grid, threads, q, kc, vc, ksp, vsp, part, ml, nh, nkv,
                                               group, hd, stride, len, chunk, scale);
                break;
            case WG_KV_F16:
                wg_attn_fast_launch<WG_KV_F16>(grid, threads, q, kc, vc, ksp, vsp, part, ml, nh, nkv,
                                               group, hd, stride, len, chunk, scale);
                break;
            case WG_KV_BF16:
                wg_attn_fast_launch<WG_KV_BF16>(grid, threads, q, kc, vc, ksp, vsp, part, ml, nh,
                                                nkv, group, hd, stride, len, chunk, scale);
                break;
            default:
                wg_attn_fast_launch<WG_KV_I8>(grid, threads, q, kc, vc, ksp, vsp, part, ml, nh, nkv,
                                              group, hd, stride, len, chunk, scale);
                break;
        }
    } else switch (width) {
        case WG_KV_F32:
            wg_attn_decode_kernel<WG_KV_F32><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ksp, vsp, part, ml, nh, nkv, group, hd, stride, len, chunk, scale);
            break;
        case WG_KV_F16:
            wg_attn_decode_kernel<WG_KV_F16><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ksp, vsp, part, ml, nh, nkv, group, hd, stride, len, chunk, scale);
            break;
        case WG_KV_BF16:
            wg_attn_decode_kernel<WG_KV_BF16><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ksp, vsp, part, ml, nh, nkv, group, hd, stride, len, chunk, scale);
            break;
        default:
            wg_attn_decode_kernel<WG_KV_I8><<<grid, threads, 0, g_stream>>>(
                q, kc, vc, ksp, vsp, part, ml, nh, nkv, group, hd, stride, len, chunk, scale);
            break;
    }
    wg_attn_combine_kernel<<<(unsigned)nh, 32, 0, g_stream>>>(part, ml, q, out, nh, hd, stride,
                                                              nchunks, gated, nchunks);
    return 0;
}


// `kc`/`vc` are the layer's KV resident in VRAM (`[pos][nkv][hd]` at `width`;
// at 8 bits `ks`/`vs` are the bf16 scales, one per 32 elements); `q` and `out`
// are host rows and go through the pinned staging buffers.
int wg_attn_decode(const float *q_host, const void *kc, const void *vc, const void *ks,
                   const void *vs, int width, int len, int nh, int nkv, int group, int hd,
                   int stride, float scale, int gated, float *out_host) {
    if (wg_reserve((size_t)nh * (size_t)stride, (size_t)nh * (size_t)hd) != 0) return -1;
    const size_t qn = (size_t)nh * (size_t)stride;
    memcpy(h_x, q_host, qn * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, qn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    const int rc = wg_attn_launch(g_x, kc, vc, ks, vs, width, len, nh, nkv, group, hd, stride,
                                  scale, gated, g_out);
    if (rc != 0) return rc;
    return wg_finish((size_t)nh * (size_t)hd, out_host);
}

void wg_attn_set_fast(int on) { g_attn_fast = on; }

// Device f32 rows -> the cache's width, in place in the mirror. `src` is a
// device pointer (`n` f32), `dst` the mirror at the append offset, `sdst` the
// scale array at the append offset (8 bits only). Synchronous on the compute
// stream, so the caller can copy the result back the moment this returns.
// Enqueue-only form, for the device-resident decode: ordered on the compute
// stream before the attention that reads the row, with no host sync.
int wg_d_kv_store(const float *src, void *dst, void *sdst, size_t n, int width, int rotate) {
    if (n == 0) return 0;
    if (width < WG_KV_F32 || width > WG_KV_I8) return -2;
    if (width == WG_KV_I8 && (n % WG_KV_BLOCK != 0 || !sdst)) return -2;
    if (rotate && n % 32 != 0) return -2;
    if (wg_streams() != 0) return -1;
    const size_t warps = (n + 31) / 32;
    const unsigned blocks = (unsigned)((warps * 32 + 255) / 256);
    // The check after the launch has to see this launch's error only: an
    // allocation that failed earlier and was handled (a prefill buffer the card
    // had no room for, answered with a fallback) leaves its error behind, and
    // reading that here refused every KV append after it.
    (void)cudaGetLastError();
    wg_kv_store_kernel<<<blocks, 256, 0, g_stream>>>(src, dst, (unsigned short *)sdst, n, width,
                                                     rotate);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_kv_store(const float *src, void *dst, void *sdst, size_t n, int width, int rotate) {
    const int rc = wg_d_kv_store(src, dst, sdst, n, width, rotate);
    if (rc != 0) return rc;
    return (int)cudaStreamSynchronize(g_stream);
}

// Synthetic-KV timing for the decode kernel alone: `reps` launches over a
// mirror the caller filled, device-side, nothing copied per rep beyond the q
// row. Returns the mean milliseconds per call, or a negative error.
float wg_attn_decode_bench(const void *kc, const void *vc, const void *ks, const void *vs,
                           int width, int len, int nh, int nkv, int group, int hd, int reps) {
    float *q = (float *)malloc((size_t)nh * hd * sizeof(float));
    float *o = (float *)malloc((size_t)nh * hd * sizeof(float));
    if (!q || !o) return -1.0f;
    for (int i = 0; i < nh * hd; ++i) q[i] = 0.01f * (float)((i * 37) % 101 - 50);
    float sc = 1.0f / sqrtf((float)hd);
    if (wg_attn_decode(q, kc, vc, ks, vs, width, len, nh, nkv, group, hd, hd, sc, 0, o) != 0) {
        free(q);
        free(o);
        return -2.0f;
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, g_stream);
    for (int r = 0; r < reps; ++r) {
        wg_attn_decode(q, kc, vc, ks, vs, width, len, nh, nkv, group, hd, hd, sc, 0, o);
    }
    cudaEventRecord(b, g_stream);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    free(q);
    free(o);
    return ms / (float)reps;
}

int wg_sync(void) { return (int)cudaDeviceSynchronize(); }

const char *wg_last_error(void) { return cudaGetErrorString(cudaGetLastError()); }

}  // extern "C"

// --- device-resident decode ----------------------------------------------------
//
// The staged entry points above copy their input in, launch, copy the result out
// and wait: ~20-35 us a call, and a 35B decode token is ~950 of them. Here the
// activations never leave the card. Every entry point below only *enqueues* on
// the compute stream and returns; the caller decides where the one host round
// trip per layer goes (the routing the pager needs). Pointers are device
// addresses throughout, except the pinned host staging of `wg_d_h2d`/`wg_d_d2h`.
//
// The projections reuse the staged path's kernels through the `*_dispatch`
// helpers, so a projection here is the same kernel, on the same shape, as the
// host-driven GPU path: the only arithmetic that is new is the glue (norms, rope,
// GatedDeltaNet, the activations), and the parity test pins that against the
// host reference.

// Sum over a block of up to 1024 threads; every thread gets the total.
__device__ float wg_block_sum(float v, float *red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = wg_warp_reduce(v);
    v = __shfl_sync(0xffffffffu, v, 0);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = ((int)threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        t = wg_warp_reduce(t);
        t = __shfl_sync(0xffffffffu, t, 0);
        if (lane == 0) red[32] = t;
    }
    __syncthreads();
    float total = red[32];
    __syncthreads();
    return total;
}

// RMSNorm of `rows` segments of `n`, segment r at `x + r*stride` -> `out + r*stride`
// (in place allowed). One block per segment.
__global__ void wg_d_rmsnorm_kernel(const float *x, float *out, const float *w, int n, int stride,
                                    float eps) {
    __shared__ float red[33];
    const float *xr = x + (size_t)blockIdx.x * stride;
    float *orow = out + (size_t)blockIdx.x * stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = wg_block_sum(ss, red);
    const float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * scale * w[i];
}

// Rotate the pair (i, i+half) of each head by the table `cs` = [cos(half), sin(half)].
__global__ void wg_d_rope_kernel(float *x, int nheads, int stride, const float *cs, int half) {
    const int h = blockIdx.x;
    if (h >= nheads) return;
    float *b = x + (size_t)h * stride;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float c = cs[i], s = cs[half + i];
        const float a = b[i], q = b[i + half];
        b[i] = a * c - q * s;
        b[i + half] = q * c + a * s;
    }
}

__global__ void wg_d_axpy_kernel(float *y, const float *x, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// y += sigmoid(c[0]) * x: Qwen2-MoE's shared-expert gate.
__global__ void wg_d_sig_axpy_kernel(float *y, const float *x, const float *c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i] * (1.0f / (1.0f + expf(-c[0])));
}

__device__ __forceinline__ float wg_silu(float v) { return v / (1.0f + expf(-v)); }

__global__ void wg_d_silu_mul_kernel(const float *g, const float *u, float *h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = wg_silu(g[i]) * u[i];
}

__global__ void wg_d_gather_kernel(const float *x, const uint16_t *perm, float *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[perm[i]];
}

// GatedDeltaNet causal depthwise conv over `taps` frames (the last `taps-1`
// pre-conv projections in `hist`, then the current one), SiLU, and the history
// shift. In place on `mixed`.
__global__ void wg_d_gdn_conv_kernel(float *mixed, float *hist, const float *w, int conv_dim,
                                     int taps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= conv_dim) return;
    const int nh = taps - 1;
    const float cur = mixed[i];
    float s = 0.0f;
    for (int j = 0; j < nh; ++j) s += w[i * taps + j] * hist[(size_t)j * conv_dim + i];
    s += w[i * taps + nh] * cur;
    for (int j = 0; j + 1 < nh; ++j) {
        hist[(size_t)j * conv_dim + i] = hist[(size_t)(j + 1) * conv_dim + i];
    }
    if (nh > 0) hist[(size_t)(nh - 1) * conv_dim + i] = cur;
    mixed[i] = wg_silu(s);
}

// One GatedDeltaNet decode step for one value head (one block per head, one
// thread per value column). Same order of operations as `attn/gdn.rs`: decay the
// state, read `S^T k`, write the delta, read `S^T q`, gated RMSNorm.
__global__ void wg_d_gdn_step_kernel(const float *mixed, const float *z, const float *b,
                                     const float *a, const float *a_log, const float *dt_bias,
                                     const float *normw, float *state, float *out, int nkh,
                                     int dk, int nvh, int dv, float eps, int sig, int tiled) {
    extern __shared__ float sh[];
    float *qn = sh;            // dk
    float *kn = sh + dk;       // dk
    float *red = sh + 2 * dk;  // 33
    const int h = blockIdx.x;
    const int hi = tiled ? (h % nkh) : (h * nkh / nvh);
    const int kd = nkh * dk;
    const float *q = mixed + (size_t)hi * dk;
    const float *k = mixed + kd + (size_t)hi * dk;
    const float *v = mixed + 2 * kd + (size_t)h * dv;

    float sq = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
        sq += q[i] * q[i];
        sk += k[i] * k[i];
    }
    sq = wg_block_sum(sq, red);
    sk = wg_block_sum(sk, red);
    const float iq = 1.0f / sqrtf(sq + 1e-6f), ik = 1.0f / sqrtf(sk + 1e-6f);
    const float qscale = 1.0f / sqrtf((float)dk);
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
        qn[i] = q[i] * iq * qscale;
        kn[i] = k[i] * ik;
    }
    __syncthreads();

    const float beta = 1.0f / (1.0f + expf(-b[h]));
    const float x = a[h] + dt_bias[h];
    const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
    const float decay = expf(-expf(a_log[h]) * sp);
    float *st = state + (size_t)h * dk * dv;

    // dv <= blockDim.x (checked by the launcher): one value column per thread.
    const int c = threadIdx.x;
    float acc = 0.0f;
    if (c < dv) {
        float kv = 0.0f;
        for (int kk = 0; kk < dk; ++kk) {
            const float sv = st[(size_t)kk * dv + c] * decay;
            st[(size_t)kk * dv + c] = sv;
            kv += sv * kn[kk];
        }
        const float delta = (v[c] - kv) * beta;
        for (int kk = 0; kk < dk; ++kk) {
            const float sv = st[(size_t)kk * dv + c] + kn[kk] * delta;
            st[(size_t)kk * dv + c] = sv;
            acc += sv * qn[kk];
        }
    }
    const float o2 = wg_block_sum(c < dv ? acc * acc : 0.0f, red);
    const float scale = 1.0f / sqrtf(o2 / (float)dv + eps);
    if (c < dv) {
        const float g = sig ? 1.0f / (1.0f + expf(-z[(size_t)h * dv + c]))
                            : wg_silu(z[(size_t)h * dv + c]);
        out[(size_t)h * dv + c] = acc * scale * normw[c] * g;
    }
}

extern "C" {

void *wg_host_alloc(size_t bytes) {
    void *p = NULL;
    if (cudaMallocHost(&p, bytes) != cudaSuccess) return NULL;
    return p;
}

void wg_host_free(void *p) {
    if (p) cudaFreeHost(p);
}

int wg_d_gemv_q4(const uint8_t *w, const float *scales, int rows, int cols, int log2group,
                 const float *x, float *out) {
    if (wg_streams() != 0) return -1;
    wg_q4_dispatch(w, scales, rows, cols, log2group, x, out);
    return 0;
}

// --- one weight read, NB activation vectors ----------------------------------
//
// A speculative verification multiplies the same weights by 2-4 rows. Launched
// row by row it reads the weights 2-4 times; this reads them once. Each vector
// keeps its own float4 accumulators and the same `wg_acc32` call order as
// `wg_gemv_q4_rows4`, so every output vector is bit-identical to the one the
// single-row kernel produces for it. x vector b starts at `x + b * xs4` (float4
// units), out vector b at `out + b * os`.
}  // extern "C" -- the batched kernel below is a template

template <int NB, int R>
__global__ __launch_bounds__(256, (NB <= 2 ? 2 : 1)) void wg_gemv_q4_rows4_n(
    const uint4 *__restrict__ w, const float *__restrict__ scales,
    const float4 *__restrict__ x, int xs4, float *__restrict__ out, int os, int rows, int cols,
    int ngroups, int log2group) {
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int cols32 = cols >> 5;
    const int stride = gridDim.x * WG_WARPS * R;
    for (int r = (blockIdx.x * WG_WARPS + wid) * R; r < rows; r += stride) {
        const uint4 *wr = w + (long)r * cols32;
        const float *sr = scales + (long)r * ngroups;
        float4 a[R][NB];
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int b = 0; b < NB; ++b) a[j][b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < cols32; i += WG_WARP) {
            const int g = (i << 5) >> log2group;
            uint4 v[R];
            float p[R];
#pragma unroll
            for (int j = 0; j < R; ++j) {
                v[j] = wr[(long)j * cols32 + i];
                p[j] = sr[(long)j * ngroups + g];
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const float4 *xr = x + (long)b * xs4 + (i << 3);
#pragma unroll
                for (int j = 0; j < R; ++j) wg_acc32(v[j], xr, p[j], a[j][b]);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float t[R];
#pragma unroll
            for (int j = 0; j < R; ++j)
                t[j] = wg_warp_reduce((a[j][b].x + a[j][b].y) + (a[j][b].z + a[j][b].w));
            if (lane == 0) {
                float *o = out + (long)b * os;
#pragma unroll
                for (int j = 0; j < R; ++j) o[r + j] = t[j];
            }
        }
    }
}

extern "C" {

// `n` (2..4) vectors against one 4-bit weight; -2 when the shape has no batched
// kernel (the caller then runs the vectors one at a time).
int wg_d_gemv_q4_n(const uint8_t *w, const float *scales, int rows, int cols, int log2group,
                   const float *x, int xs, float *out, int os, int n) {
    if (wg_streams() != 0) return -1;
    const int group = 1 << log2group;
    const int ngroups = (cols + group - 1) / group;
    if ((cols & 31) != 0 || (group & 31) != 0 || (rows & 3) != 0 || (xs & 3) != 0 || n < 2 || n > 4)
        return -2;
    const uint4 *wv = (const uint4 *)w;
    const float4 *xv = (const float4 *)x;
    // Accumulator registers are R * NB float4: keep that at 8 so the kernel stays
    // near 100 registers (three blocks per SM) instead of spilling at 255.
    auto grid = [&](int r) {
        int pb = WG_WARPS * r;
        int g = (rows + pb - 1) / pb;
        return dim3((unsigned)(g > 65535 ? 65535 : g));
    };
    static int variant = -1;
    if (variant < 0) {
        const char *e = getenv("WEAVER_GEMVN");
        variant = e ? atoi(e) : 0;
    }
    if (n == 2 && variant == 1 && (rows & 7) == 0) {
        wg_gemv_q4_rows4_n<2, 8><<<grid(8), 256, 0, g_stream>>>(wv, scales, xv, xs >> 2, out, os, rows, cols, ngroups, log2group);
        return 0;
    }
    if (n == 4 && variant == 2) {
        wg_gemv_q4_rows4_n<2, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv, xs >> 2, out, os, rows, cols, ngroups, log2group);
        wg_gemv_q4_rows4_n<2, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv + 2 * (xs >> 2), xs >> 2, out + 2 * (long)os, os, rows, cols, ngroups, log2group);
        return 0;
    }
    if (n == 3 && variant == 2) {
        wg_gemv_q4_rows4_n<2, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv, xs >> 2, out, os, rows, cols, ngroups, log2group);
        wg_gemv_q4_rows4_n<1, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv + 2 * (xs >> 2), xs >> 2, out + 2 * (long)os, os, rows, cols, ngroups, log2group);
        return 0;
    }
    switch (n) {
    case 2:
        wg_gemv_q4_rows4_n<2, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv, xs >> 2, out, os, rows, cols, ngroups, log2group);
        break;
    case 3:
        wg_gemv_q4_rows4_n<3, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv, xs >> 2, out, os, rows, cols, ngroups, log2group);
        break;
    default:
        wg_gemv_q4_rows4_n<4, 4><<<grid(4), 256, 0, g_stream>>>(wv, scales, xv, xs >> 2, out, os, rows, cols, ngroups, log2group);
        break;
    }
    return 0;
}

int wg_d_gemv_bf16(const uint16_t *w, int rows, int cols, const float *x, float *out) {
    if (wg_streams() != 0) return -1;
    wg_bf16_dispatch(w, rows, cols, x, out);
    return 0;
}

int wg_d_gemv_f32(const float *w, int rows, int cols, const float *x, float *out) {
    if (wg_streams() != 0) return -1;
    wg_f32_dispatch(w, rows, cols, x, out);
    return 0;
}

int wg_d_bias(float *out, const float *bias, int rows) {
    add_bias_kernel<<<(rows + 255) / 256, 256, 0, g_stream>>>(out, bias, rows);
    return 0;
}

int wg_d_rmsnorm(const float *x, float *out, const float *w, int n, int rows, int stride, float eps) {
    if (rows <= 0 || n <= 0) return -1;
    int t = n >= 1024 ? 1024 : ((n + 31) / 32) * 32;
    wg_d_rmsnorm_kernel<<<rows, t, 0, g_stream>>>(x, out, w, n, stride, eps);
    return 0;
}

int wg_d_rope(float *x, int nheads, int stride, const float *cs, int half) {
    if (nheads <= 0 || half <= 0) return 0;
    wg_d_rope_kernel<<<nheads, 64, 0, g_stream>>>(x, nheads, stride, cs, half);
    return 0;
}

int wg_d_axpy(float *y, const float *x, float a, int n) {
    wg_d_axpy_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(y, x, a, n);
    return 0;
}

int wg_d_sig_axpy(float *y, const float *x, const float *c, int n) {
    wg_d_sig_axpy_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(y, x, c, n);
    return 0;
}

int wg_d_silu_mul(const float *g, const float *u, float *h, int n) {
    wg_d_silu_mul_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(g, u, h, n);
    return 0;
}

int wg_d_gather(const float *x, const uint16_t *perm, float *out, int n) {
    wg_d_gather_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(x, perm, out, n);
    return 0;
}

int wg_d_gdn_conv(float *mixed, float *hist, const float *w, int conv_dim, int taps) {
    if (taps <= 0) return -1;
    wg_d_gdn_conv_kernel<<<(conv_dim + 255) / 256, 256, 0, g_stream>>>(mixed, hist, w, conv_dim,
                                                                     taps);
    return 0;
}

int wg_d_gdn_step(const float *mixed, const float *z, const float *b, const float *a,
                  const float *a_log, const float *dt_bias, const float *normw, float *state,
                  float *out, int nkh, int dk, int nvh, int dv, float eps) {
    if (dv <= 0 || dv > 1024 || dk <= 0 || nvh <= 0 || nkh <= 0) return -2;
    int t = ((dv + 31) / 32) * 32;
    size_t shm = (size_t)(2 * dk + 33) * sizeof(float);
    wg_d_gdn_step_kernel<<<nvh, t, shm, g_stream>>>(mixed, z, b, a, a_log, dt_bias, normw, state,
                                                   out, nkh, dk, nvh, dv, eps, 0, 0);
    return 0;
}

// The step with its gate and head order explicit: `sig` gates the norm with
// sigmoid(z) instead of silu(z); `tiled` reads value head h's key head as
// h % nkh (llama.cpp's file order) instead of h / (nvh / nkh) (HF order).
int wg_d_gdn_step_ex(const float *mixed, const float *z, const float *b, const float *a,
                     const float *a_log, const float *dt_bias, const float *normw, float *state,
                     float *out, int nkh, int dk, int nvh, int dv, float eps, int sig, int tiled) {
    if (dv <= 0 || dv > 1024 || dk <= 0 || nvh <= 0 || nkh <= 0) return -2;
    int t = ((dv + 31) / 32) * 32;
    size_t shm = (size_t)(2 * dk + 33) * sizeof(float);
    wg_d_gdn_step_kernel<<<nvh, t, shm, g_stream>>>(mixed, z, b, a, a_log, dt_bias, normw, state,
                                                   out, nkh, dk, nvh, dv, eps, sig, tiled);
    return 0;
}

int wg_d_gdn_step_sig(const float *mixed, const float *z, const float *b, const float *a,
                      const float *a_log, const float *dt_bias, const float *normw, float *state,
                      float *out, int nkh, int dk, int nvh, int dv, float eps) {
    if (dv <= 0 || dv > 1024 || dk <= 0 || nvh <= 0 || nkh <= 0) return -2;
    int t = ((dv + 31) / 32) * 32;
    size_t shm = (size_t)(2 * dk + 33) * sizeof(float);
    wg_d_gdn_step_kernel<<<nvh, t, shm, g_stream>>>(mixed, z, b, a, a_log, dt_bias, normw, state,
                                                   out, nkh, dk, nvh, dv, eps, 1, 1);
    return 0;
}

int wg_d_attn(const float *q, const void *kc, const void *vc, const void *ks, const void *vs,
              int width, int len, int nh, int nkv, int group, int hd, int stride, float scale,
              int gated, float *out) {
    return wg_attn_launch(q, kc, vc, ks, vs, width, len, nh, nkv, group, hd, stride, scale, gated,
                          out);
}

// `nq` (2..) rows of one verification block against one KV mirror holding the
// block's own rows: row r (queries `q + r * qrs`, output `out + r * ors`) attends
// to the first `len0 + r` positions. One pass over the KV for all of them, on the
// tensor-core kernel. -2 when the shape or the cut does not allow it (the caller
// then runs the rows one at a time).
int wg_d_attn_mq(const float *q, int qrs, const void *kc, const void *vc, const void *ks,
                 const void *vs, int width, int len0, int nq, int nh, int nkv, int group, int hd,
                 int stride, float scale, int gated, float *out, int ors) {
    if (nq < 2 || group * nq > 8 || nh != nkv * group || len0 <= 0) return -2;
    if (width != WG_KV_I8 || !(hd == 64 || hd == 128 || hd == 256) || hd % WG_KV_BLOCK != 0) return -2;
    if (!ks || !vs || stride < hd) return -2;
    if (g_attn_fast != 2 && g_attn_fast != 4) return -2;
    int slice, nsl0;
    wg_tc_slicing(len0, &slice, &nsl0);
    int nslast = 0;
    for (int r = 0; r < nq; ++r) {
        int s_r, n_r;
        wg_tc_slicing(len0 + r, &s_r, &n_r);
        if (s_r != slice) return -2;
        nslast = n_r;
    }
    if (wg_streams() != 0) return -1;
    const size_t pst = (size_t)nh * (size_t)nslast * (size_t)hd;
    const size_t mst = (size_t)nh * (size_t)nslast * 2;
    if (wg_attn_reserve((size_t)nq * (pst + mst)) != 0) return -1;
    float *part = g_attn_part;
    float *ml = g_attn_part + (size_t)nq * pst;
    dim3 tgrid((unsigned)nkv, (unsigned)((nslast + WG_TC_WARPS - 1) / WG_TC_WARPS));
    wg_attn_tc_i8_launch(tgrid, q, kc, vc, (const unsigned short *)ks, (const unsigned short *)vs,
                         part, ml, nkv, group, hd, stride, len0, slice, nslast, scale, nq, qrs, pst,
                         mst);
    for (int r = 0; r < nq; ++r) {
        int s_r, n_r;
        wg_tc_slicing(len0 + r, &s_r, &n_r);
        wg_attn_combine_kernel<<<(unsigned)nh, 32, 0, g_stream>>>(
            part + (size_t)r * pst, ml + (size_t)r * mst, q + (size_t)r * qrs, out + (size_t)r * ors,
            nh, hd, stride, n_r, gated, nslast);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Rotate a device query for an 8-bit cache: `attn::rotate_q_i8` on the card.
// One warp per 32-dim block of the first `hd` dims of each head; the gate half
// of a gated row is left alone.
int wg_d_rotq(float *q, int nh, int stride, int hd) {
    if (hd % 32 != 0 || nh <= 0) return -2;
    if (wg_streams() != 0) return -1;
    const int warps = nh * (hd / 32);
    wg_rotq_kernel<<<(unsigned)((warps * 32 + 255) / 256), 256, 0, g_stream>>>(q, nh, stride, hd);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_d_copy(void *dst, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -1;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream) == cudaSuccess ? 0
                                                                                               : -1;
}

int wg_d_h2d(void *dst, const void *host, size_t bytes) {
    if (wg_streams() != 0) return -1;
    return cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess ? 0
                                                                                             : -1;
}

int wg_d_d2h(void *host, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -1;
    return cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, g_stream) == cudaSuccess ? 0
                                                                                             : -1;
}

int wg_d_sync(void) {
    if (wg_streams() != 0) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

}  // extern "C"

// --- device-resident decode: per-stage GPU time (WEAVER_PROF) -------------------
//
// Events on the compute stream, recorded around blocks of launches that have no
// host wait inside them, so the interval between a pair is the GPU's own time for
// that block (plus any launch gap the host leaves). Read after the step's sync.
#define WG_PROF_EVENTS 4096
static cudaEvent_t g_prof_ev[WG_PROF_EVENTS];

extern "C" {

int wg_prof_mark(int i) {
    if (i < 0 || i >= WG_PROF_EVENTS || wg_streams() != 0) return -1;
    if (!g_prof_ev[i] && cudaEventCreate(&g_prof_ev[i]) != cudaSuccess) return -1;
    return cudaEventRecord(g_prof_ev[i], g_stream) == cudaSuccess ? 0 : -1;
}

float wg_prof_between(int a, int b) {
    float ms = 0.0f;
    if (a < 0 || b < 0 || a >= WG_PROF_EVENTS || b >= WG_PROF_EVENTS) return 0.0f;
    if (cudaEventElapsedTime(&ms, g_prof_ev[a], g_prof_ev[b]) != cudaSuccess) return 0.0f;
    return ms;
}

}  // extern "C"

// ============================================================================
// --- prefill on the device: long prompts --------------------------------------
// ============================================================================
//
// Three kernels that turn a long prefill from a host problem into a card one:
//
// * `wg_sgemm_host`  — the MoE router for many rows at once, in f32 (a top-k
//   selection is decided by these numbers, so they stay at full width).
// * `wg_gdn_prefill` — the GatedDeltaNet recurrence, one block per value head,
//   with the causal conv fused in. It is the recurrent form, not the chunked
//   one: the same arithmetic as the host loop, so parity is f32 rounding, and
//   a 128x128 state per head fits in shared memory.
// * `wg_attn_prefill` — causal GQA flash attention on the tensor cores, many
//   query rows against the whole cache. Its softmax state (m, l, O) lives in
//   global memory between launches, so the cache can be streamed through the
//   card a segment at a time and never has to be resident in VRAM.
//
// All of them stage through their own buffers (`g_pf_*`), grown on demand and
// dropped by `wg_prefill_release`, so a prefill borrows VRAM and gives it back
// before decode needs it for the KV mirror.

static float *g_pf_a = NULL;
static size_t g_pf_acap = 0;
static float *g_pf_b = NULL;
static size_t g_pf_bcap = 0;
static float *g_pf_c = NULL;
static size_t g_pf_ccap = 0;
static float *g_pf_d = NULL;
static size_t g_pf_dcap = 0;

static int wg_pf_grow(void **p, size_t *cap, size_t bytes) {
    if (*cap >= bytes) return 0;
    if (*p) cudaFree(*p);
    *p = NULL;
    *cap = 0;
    if (cudaMalloc(p, bytes) != cudaSuccess) {
        *p = NULL;
        cudaGetLastError();
        return -1;
    }
    *cap = bytes;
    return 0;
}

#define PF_GROW(buf, cap, bytes) wg_pf_grow((void **)&(buf), &(cap), (bytes))

// A pinned bounce buffer for the prefill's big per-layer transfers (a layer's
// rows up, its result down). From pageable memory those ran at ~1 GB/s on this
// box (the MoE block's staging alone was 20 s of a 32k prefill); a memcpy into
// pinned memory and a DMA out of it is several times that. The buffer is reused
// across calls, so each helper finishes any copy still reading it first.
static void *g_pin = NULL;
static size_t g_pincap = 0;

static int wg_pin_grow(size_t bytes) {
    if (g_pincap >= bytes) return 0;
    if (g_pin) cudaFreeHost(g_pin);
    g_pin = NULL;
    g_pincap = 0;
    if (cudaHostAlloc(&g_pin, bytes, cudaHostAllocDefault) != cudaSuccess) {
        g_pin = NULL;
        cudaGetLastError();
        return -1;
    }
    g_pincap = bytes;
    return 0;
}

static int wg_h2d_pin(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    if (wg_pin_grow(bytes) != 0) {
        // No pinned memory to spare: the pageable copy still works.
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess
                   ? 0
                   : -1;
    }
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    memcpy(g_pin, src, bytes);
    return cudaMemcpyAsync(dst, g_pin, bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess ? 0
                                                                                                : -1;
}

__global__ void wg_add_kernel(float *__restrict__ y, const float *__restrict__ x, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

static int wg_add_dev(float *y, const float *x, size_t n) {
    if (n == 0) return 0;
    wg_add_kernel<<<(unsigned)((n + 255) / 256), 256, 0, g_stream>>>(y, x, (long)n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Device -> host through the bounce, waited for. `add`: `dst += src` (f32)
// instead of a copy, so a caller accumulating into its output needs no
// temporary of its own.
static int wg_d2h_pin(void *dst, const void *src, size_t bytes, int add) {
    if (bytes == 0) return 0;
    if (wg_pin_grow(bytes) != 0) {
        if (add) return -1;
        if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) {
            return -1;
        }
        return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
    }
    if (cudaMemcpyAsync(g_pin, src, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess ||
        cudaStreamSynchronize(g_stream) != cudaSuccess) {
        return -1;
    }
    if (add) {
        float *o = (float *)dst;
        const float *a = (const float *)g_pin;
        const size_t n = bytes / sizeof(float);
        for (size_t i = 0; i < n; ++i) o[i] += a[i];
    } else {
        memcpy(dst, g_pin, bytes);
    }
    return 0;
}

// --- f32 SIMT GEMM (router) ---------------------------------------------------
#define SG_BM 64
#define SG_BN 64
#define SG_BK 16

__global__ __launch_bounds__(256) void wg_sgemm_kernel(const float *__restrict__ w,
                                                       const float *__restrict__ x,
                                                       float *__restrict__ out, int rows, int cols,
                                                       int n) {
    __shared__ float Ws[SG_BK][SG_BM + 4];
    __shared__ float Xs[SG_BK][SG_BN + 4];
    const int tid = threadIdx.x, tr = tid >> 4, tc = tid & 15;
    const int m0 = blockIdx.x * SG_BM, n0 = blockIdx.y * SG_BN;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += SG_BK) {
        for (int i = tid; i < SG_BM * SG_BK; i += 256) {
            const int r = i / SG_BK, k = i % SG_BK, gr = m0 + r, gk = k0 + k;
            Ws[k][r] = (gr < rows && gk < cols) ? w[(long)gr * cols + gk] : 0.0f;
        }
        for (int i = tid; i < SG_BN * SG_BK; i += 256) {
            const int t = i / SG_BK, k = i % SG_BK, gt = n0 + t, gk = k0 + k;
            Xs[k][t] = (gt < n && gk < cols) ? x[(long)gt * cols + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < SG_BK; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Ws[k][tr * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Xs[k][tc * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = m0 + tr * 4 + i, t = n0 + tc * 4 + j;
            if (r < rows && t < n) out[(long)t * rows + r] = acc[i][j];
        }
}

// --- GatedDeltaNet, recurrent, one block per value head -------------------------
//
// Per token, per head (the host loop's math, with the decay folded into the
// two passes over the state instead of a third):
//   q, k  = l2norm(silu(conv(...)))            (q also / sqrt(dk))
//   kv    = decay * (S^T k)
//   delta = (v - kv) * beta
//   S     = decay * S + k delta^T
//   o     = rmsnorm(S^T q) * norm * silu(z)
// Thread (j, p) owns value column j and the p-th slice of the key rows, so
// S^T k and S^T q are `ks` partial sums per column, combined through `part`.

__device__ __forceinline__ float wg_softplus(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float wg_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One conv'd channel at token t: silu(sum_j conv[ch][j] * frame(t - hist + j)[ch]).
__device__ __forceinline__ float wg_gdn_conv(const float *__restrict__ mixed,
                                             const float *__restrict__ histb,
                                             const float *__restrict__ conv, int t, int ch, int cd,
                                             int taps) {
    const int hist = taps - 1;
    float s = 0.0f;
    for (int jj = 0; jj < taps; ++jj) {
        const int src = t - hist + jj;
        const float f =
            (src >= 0) ? mixed[(long)src * cd + ch] : histb[(long)(src + hist) * cd + ch];
        s += conv[ch * taps + jj] * f;
    }
    return wg_silu(s);
}

// Everything that does not depend on the recurrence runs in parallel over the
// tokens first, so the serial loop is only the state update:
//   wg_gdn_conv_k : cbuf[t][ch] = silu(conv(mixed)[t][ch])        (n x cd)
//   wg_gdn_norm_k : l2-normalize q and k per (t, key head), q / sqrt(dk)
//   wg_gdn_gates_k: bb <- beta = sigmoid(b), aa <- decay = exp(-exp(a_log) softplus(a + dt))
//   wg_gdn_scan   : the recurrence, writes the raw S^T q to obuf
//   wg_gdn_out_k  : zo = rmsnorm(obuf) * norm * silu(z)          per (t, head)

__global__ void wg_gdn_conv_k(const float *__restrict__ mixed, const float *__restrict__ histb,
                              const float *__restrict__ conv, float *__restrict__ cbuf, int n,
                              int cd, int taps) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n * cd) return;
    const int t = (int)(i / cd), ch = (int)(i % cd);
    cbuf[i] = wg_gdn_conv(mixed, histb, conv, t, ch, cd, taps);
}

// One warp per (t, key head): both the q slice and the k slice of that head.
__global__ void wg_gdn_norm_k(float *__restrict__ cbuf, int n, int cd, int nkh, int dk) {
    const long w = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= (long)n * nkh) return;
    const int t = (int)(w / nkh), hk = (int)(w % nkh);
    const int kd = nkh * dk;
    float *q = cbuf + (long)t * cd + (long)hk * dk;
    float *k = cbuf + (long)t * cd + kd + (long)hk * dk;
    float sq = 0.0f, sk = 0.0f;
    for (int i = lane; i < dk; i += 32) {
        sq += q[i] * q[i];
        sk += k[i] * k[i];
    }
    sq = wg_warp_sum(sq);
    sk = wg_warp_sum(sk);
    const float iq = 1.0f / sqrtf(sq + 1e-6f), ik = 1.0f / sqrtf(sk + 1e-6f);
    const float qscale = 1.0f / sqrtf((float)dk);
    for (int i = lane; i < dk; i += 32) {
        q[i] = q[i] * iq * qscale;
        k[i] = k[i] * ik;
    }
}

__global__ void wg_gdn_gates_k(float *__restrict__ bb, float *__restrict__ aa,
                               const float *__restrict__ a_log, const float *__restrict__ dt_bias,
                               int n, int nvh) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n * nvh) return;
    const int h = (int)(i % nvh);
    bb[i] = 1.0f / (1.0f + expf(-bb[i]));
    aa[i] = expf(-expf(a_log[h]) * wg_softplus(aa[i] + dt_bias[h]));
}

// The recurrence. Every value column evolves on its own (column j's state,
// S^T k and update read only q, k, v[j] and the gates), so a head's `dv`
// columns are cut into slices of `cw`, one block per (head, slice): on the 35B
// that is 128 blocks instead of 32 on a 24-SM card, and a 128 x 32 state slice
// (16 KB) instead of 128 x 128 per block. Thread (j, p) owns column j of the
// slice and the p-th slice of key rows. The next token's q, k, v and gates are
// loaded into registers while this token computes and land in the other half
// of a double buffer, so the loop never waits on global memory. Per column the
// arithmetic is the unsplit kernel's, in the same order.
__global__ void wg_gdn_scan(const float *__restrict__ cbuf,  // [n][cd] conv'd, normed
                            const float *__restrict__ beta,  // [n][nvh]
                            const float *__restrict__ decay, // [n][nvh]
                            float *__restrict__ obuf,        // [n][vd] raw S^T q
                            float *__restrict__ state,       // [nvh][dk][dv]
                            int n, int cd, int nkh, int nvh, int dk, int dv, int cw, int ks) {
    extern __shared__ float sm[];
    const int per = 2 * dk + cw;    // q | k | this slice of v
    float *S = sm;                  // dk*cw
    float *buf = S + dk * cw;       // 2 * (per + 2)
    float *part = buf + 2 * (per + 2);  // ks*cw
    float *dl = part + ks * cw;     // cw
    const int nsplit = dv / cw;
    const int h = blockIdx.x / nsplit, c0 = (blockIdx.x % nsplit) * cw;
    const int hi = h * nkh / nvh;
    const int kd = nkh * dk;
    const int tid = threadIdx.x, nthr = blockDim.x;
    const bool active = tid < cw * ks;
    const int j = tid % cw, p = tid / cw;
    const int rp = dk / ks, k0 = p * rp;
    float *st = state + (long)h * dk * dv + c0;
    for (int i = tid; i < dk * cw; i += nthr) S[i] = st[(long)(i / cw) * dv + i % cw];

    // Element e of a token's buffer: q[e], k[e - dk], v[c0 + e - 2dk], then beta, decay.
    auto src = [&](int t, int e) -> float {
        const float *row = cbuf + (long)t * cd;
        if (e < dk) return row[hi * dk + e];
        if (e < 2 * dk) return row[kd + hi * dk + (e - dk)];
        if (e < per) return row[2 * kd + h * dv + c0 + (e - 2 * dk)];
        if (e == per) return beta[(long)t * nvh + h];
        return decay[(long)t * nvh + h];
    };
    const int tot = per + 2;
    const int mine = (tot + nthr - 1) / nthr;  // <= 4 on every shape in use
    float pre[4];
    for (int c = 0; c < mine && c < 4; ++c) {
        const int e = tid + c * nthr;
        if (e < tot && n > 0) buf[e] = src(0, e);
    }
    __syncthreads();

    for (int t = 0; t < n; ++t) {
        const float *cur = buf + (t & 1) * tot;
        float *nxt = buf + ((t + 1) & 1) * tot;
        const bool more = t + 1 < n;
        for (int c = 0; c < mine && c < 4; ++c) {
            const int e = tid + c * nthr;
            pre[c] = (more && e < tot) ? src(t + 1, e) : 0.0f;
        }
        const float *qs = cur, *kk = cur + dk, *vv = cur + 2 * dk;
        const float b = cur[per], dcy = cur[per + 1];
        if (active) {
            float acc = 0.0f;
            for (int k = k0; k < k0 + rp; ++k) acc += S[k * cw + j] * kk[k];
            part[p * cw + j] = acc;
        }
        __syncthreads();
        if (active && p == 0) {
            float kv = 0.0f;
            for (int pp = 0; pp < ks; ++pp) kv += part[pp * cw + j];
            dl[j] = (vv[j] - kv * dcy) * b;
        }
        __syncthreads();
        if (active) {
            float acc = 0.0f;
            const float d = dl[j];
            for (int k = k0; k < k0 + rp; ++k) {
                const float s = S[k * cw + j] * dcy + kk[k] * d;
                S[k * cw + j] = s;
                acc += s * qs[k];
            }
            part[p * cw + j] = acc;
        }
        if (more) {
            for (int c = 0; c < mine && c < 4; ++c) {
                const int e = tid + c * nthr;
                if (e < tot) nxt[e] = pre[c];
            }
        }
        __syncthreads();
        if (active && p == 0) {
            float o = 0.0f;
            for (int pp = 0; pp < ks; ++pp) o += part[pp * cw + j];
            obuf[(long)t * nvh * dv + (long)h * dv + c0 + j] = o;
        }
        __syncthreads();
    }
    for (int i = tid; i < dk * cw; i += nthr) st[(long)(i / cw) * dv + i % cw] = S[i];
}

// The scan's launch shape: the column slice `cw`, the key-row split `ks`, the
// threads and the shared memory, with the attribute raised when it is needed.
// -2 for a shape the kernel does not take, -1 if the attribute is refused.
static int wg_gdn_scan_cfg(int dk, int dv, int *cw, int *ks, int *threads, size_t *smem) {
    int c = (dv % 32 == 0) ? 32 : dv;
    int k = 256 / c;
    if (k < 1) k = 1;
    if (k > dk) k = dk;
    while (dk % k) --k;
    int th = c * k;
    if (th < 64) th = 64;
    th = (th + 31) / 32 * 32;
    if (th > 1024) return -2;
    const int per = 2 * dk + c;
    if ((per + 2 + th - 1) / th > 4) return -2;
    const size_t sm = ((size_t)dk * c + 2 * (size_t)(per + 2) + (size_t)k * c + c) * sizeof(float);
    if (sm > 99 * 1024 || (g_smem_optin && sm > g_smem_optin)) return -2;  // over this card's limit
    static size_t smem_set = 0;
    if (sm > 48 * 1024 && smem_set < sm) {
        if (cudaFuncSetAttribute(wg_gdn_scan, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)sm) != cudaSuccess) {
            cudaGetLastError();  // a pending error would fail the caller's next launch
            return -1;
        }
        smem_set = sm;
    }
    *cw = c;
    *ks = k;
    *threads = th;
    *smem = sm;
    return 0;
}

// --- GatedDeltaNet, chunkwise-parallel (the WY / UT form) -----------------------
//
// The recurrence S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T, o_t = S_t^T q_t,
// cut into chunks of 64 tokens. With cum_i the in-chunk running sum of log a and
// D the chunk's "delta" rows (d_i = b_i (v_i - a_i S_{i-1}^T k_i)):
//   (I + A) D = b v - diag(b e^cum) K S_0,   A_ij = b_i e^(cum_i - cum_j) k_i.k_j  (j < i)
//   o_i = e^cum_i q_i S_0 + sum_(l<=i) e^(cum_i - cum_l) (q_i.k_l) d_l
//   S_end = e^cum_C S_0 + sum_l e^(cum_C - cum_l) k_l d_l^T
// Only decay *differences* ever appear (every exponent is <= 0), so nothing
// overflows however long the chunk or small the gate.
// Stage 1 (wg_gdn_chunk_prep) is independent of the state, so it runs over every
// (chunk, head) at once: A, P = e^(cum_i - cum_l) q_i.k_l, and the triangular solves
// U = (I+A)^-1 b v, W = (I+A)^-1 b e^cum K. Stage 2 (wg_gdn_chunk_scan) is the only
// serial part: per chunk, three small matmuls against the state. All fp32.

#define GC_C 64
#define GC_D 128
#define GC_LD 129
#define GC_LA 65
// Per (head, chunk) workspace, in floats: U, W, P, then e^cum q, the (zero-padded) k rows, cum.
#define GC_WS_Q (GC_C * GC_D * 2 + GC_C * GC_C)
#define GC_WS_K (GC_WS_Q + GC_C * GC_D)
#define GC_WS_CUM (GC_WS_K + GC_C * GC_D)
#define GC_WS (GC_WS_CUM + GC_C)
#define GC_SEG 1024
#define GC_PREP_SMEM ((size_t)(2 * GC_C * GC_LD + 2 * GC_C * GC_LA + 2 * GC_C) * sizeof(float))
#define GC_SCAN_SMEM ((size_t)(GC_D * 32 + 3 * GC_C * 32) * sizeof(float))

// bb <- beta = sigmoid(b), aa <- log decay = -exp(a_log) softplus(a + dt).
__global__ void wg_gdn_gates_log_k(float *__restrict__ bb, float *__restrict__ aa,
                                   const float *__restrict__ a_log,
                                   const float *__restrict__ dt_bias, int n, int nvh) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n * nvh) return;
    const int h = (int)(i % nvh);
    bb[i] = 1.0f / (1.0f + expf(-bb[i]));
    aa[i] = -expf(a_log[h]) * wg_softplus(aa[i] + dt_bias[h]);
}

__global__ __launch_bounds__(256) void wg_gdn_chunk_prep(
    const float *__restrict__ cbuf, const float *__restrict__ beta,
    const float *__restrict__ glog, float *__restrict__ ws, int nseg, int cd, int nkh, int nvh) {
    extern __shared__ float sm[];
    float *Ks = sm, *Qs = Ks + GC_C * GC_LD, *As = Qs + GC_C * GC_LD, *Ps = As + GC_C * GC_LA;
    float *cum = Ps + GC_C * GC_LA, *bt = cum + GC_C;
    const int c = blockIdx.x, h = blockIdx.y, hi = h * nkh / nvh, kd = nkh * GC_D;
    const int tid = threadIdx.x, t0 = c * GC_C;
    float *blk = ws + ((size_t)h * gridDim.x + c) * GC_WS;
    for (int e = tid; e < GC_C * GC_D / 4; e += 256) {
        const int i = e / (GC_D / 4), d4 = (e % (GC_D / 4)) * 4;
        float4 kq = make_float4(0, 0, 0, 0), qq = kq;
        if (t0 + i < nseg) {
            const float *row = cbuf + (long)(t0 + i) * cd;
            qq = *(const float4 *)(row + hi * GC_D + d4);
            kq = *(const float4 *)(row + kd + hi * GC_D + d4);
        }
        float *kp = Ks + i * GC_LD + d4, *qp = Qs + i * GC_LD + d4;
        kp[0] = kq.x; kp[1] = kq.y; kp[2] = kq.z; kp[3] = kq.w;
        qp[0] = qq.x; qp[1] = qq.y; qp[2] = qq.z; qp[3] = qq.w;
    }
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < GC_C; ++i) {
            const bool ok = t0 + i < nseg;
            s += ok ? glog[(long)(t0 + i) * nvh + h] : 0.0f;
            cum[i] = s;
            bt[i] = ok ? beta[(long)(t0 + i) * nvh + h] : 0.0f;
        }
    }
    __syncthreads();
    {
        const int ti = tid >> 4, tj = tid & 15;
        float a[4][4], p[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int q = 0; q < 4; ++q) a[r][q] = p[r][q] = 0.0f;
        for (int d = 0; d < GC_D; ++d) {
            float ki[4], qi[4], kj[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                ki[r] = Ks[(ti * 4 + r) * GC_LD + d];
                qi[r] = Qs[(ti * 4 + r) * GC_LD + d];
                kj[r] = Ks[(tj * 4 + r) * GC_LD + d];
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a[r][q] += ki[r] * kj[q];
                    p[r][q] += qi[r] * kj[q];
                }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = ti * 4 + r, j = tj * 4 + q;
                const float e = (j <= i) ? expf(cum[i] - cum[j]) : 0.0f;
                As[i * GC_LA + j] = (j < i) ? bt[i] * e * a[r][q] : 0.0f;
                Ps[i * GC_LA + j] = (j <= i) ? e * p[r][q] : 0.0f;
            }
    }
    __syncthreads();
    for (int e = tid; e < GC_C * GC_C; e += 256)
        blk[2 * GC_C * GC_D + e] = Ps[(e >> 6) * GC_LA + (e & 63)];
    if (tid < GC_C) blk[GC_WS_CUM + tid] = cum[tid];
    for (int e = tid; e < GC_C * GC_D; e += 256) {
        const int i = e >> 7, d = e & 127;
        blk[GC_WS_Q + e] = Qs[i * GC_LD + d] * expf(cum[i]);
        blk[GC_WS_K + e] = Ks[i * GC_LD + d];
    }
    // right-hand sides: b v (into Qs) and b e^cum K (in place in Ks)
    for (int e = tid; e < GC_C * GC_D; e += 256) {
        const int i = e >> 7, d = e & 127;
        const float v = (t0 + i < nseg) ? cbuf[(long)(t0 + i) * cd + 2 * kd + h * GC_D + d] : 0.0f;
        Qs[i * GC_LD + d] = bt[i] * v;
        Ks[i * GC_LD + d] *= bt[i] * expf(cum[i]);
    }
    __syncthreads();
    {
        const bool isW = tid >= 128;
        const int d = tid & 127;
        float *X = isW ? Ks : Qs;
        float *out = blk + (isW ? GC_C * GC_D : 0);
        for (int ib = 0; ib < GC_C / 4; ++ib) {
            const int i0 = ib * 4;
            float acc[4] = {0, 0, 0, 0}, xq[4];
            for (int j = 0; j < i0; ++j) {
                const float x = X[j * GC_LD + d];
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[r] += As[(i0 + r) * GC_LA + j] * x;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = X[(i0 + r) * GC_LD + d] - acc[r];
#pragma unroll
                for (int q = 0; q < r; ++q) v -= As[(i0 + r) * GC_LA + i0 + q] * xq[q];
                xq[r] = v;
                X[(i0 + r) * GC_LD + d] = v;
                out[(i0 + r) * GC_D + d] = v;
            }
        }
    }
}

using namespace nvcuda;
// c += a * b with both operands split into a TF32 high part and the TF32 rounding
// of the remainder: three tensor-core products give an fp32-class result (one TF32
// product alone is ~5e-4 relative, like the fp16 activations; this keeps the chunked
// scan at the recurrent kernel's accuracy).
template <typename FA, typename FB, typename FC>
__device__ __forceinline__ void wg_mma3x(FC &c, const FA &a, const FB &b) {
    FA ah, al;
    FB bh, bl;
#pragma unroll
    for (int i = 0; i < FA::num_elements; ++i) {
        const float h = wmma::__float_to_tf32(a.x[i]);
        ah.x[i] = h;
        al.x[i] = wmma::__float_to_tf32(a.x[i] - h);
    }
#pragma unroll
    for (int i = 0; i < FB::num_elements; ++i) {
        const float h = wmma::__float_to_tf32(b.x[i]);
        bh.x[i] = h;
        bl.x[i] = wmma::__float_to_tf32(b.x[i] - h);
    }
    wmma::mma_sync(c, al, bh, c);
    wmma::mma_sync(c, ah, bl, c);
    wmma::mma_sync(c, ah, bh, c);
}

// One block per (head, 32 value columns); the columns never interact. The three
// matmuls against the state and the P*D product run on the tensor cores (TF32
// inputs, fp32 accumulate); the state itself stays fp32 in shared memory.
__global__ __launch_bounds__(256) void wg_gdn_chunk_scan(
    const float *__restrict__ ws, float *__restrict__ obuf, float *__restrict__ state, int nseg,
    int nvh, int nch) {
#if WG_SM75
    // TF32 is sm_80+; `wg_gdn_chunk_ok` keeps sm_75 on the recurrent scan.
    __trap();
#else
    using namespace nvcuda;
    extern __shared__ __align__(32) float sm[];
    float *S = sm, *Dm = S + GC_D * 32, *D2 = Dm + GC_C * 32, *Tq = D2 + GC_C * 32;
    const int h = blockIdx.x >> 2, c0 = (blockIdx.x & 3) * 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float *st = state + (size_t)h * GC_D * GC_D + c0;
    for (int e = tid; e < GC_D * 32; e += 256) S[e] = st[(size_t)(e >> 5) * GC_D + (e & 31)];
    __syncthreads();
    const int mt = warp & 3, nt = warp >> 2;  // this warp's 16 x 16 tile of a 64 x 32 product
    for (int c = 0; c < nch; ++c) {
        const float *blk = ws + ((size_t)h * nch + c) * GC_WS;
        const float *U = blk, *W = blk + GC_C * GC_D, *P = blk + 2 * GC_C * GC_D;
        const float *Qp = blk + GC_WS_Q, *Kt = blk + GC_WS_K, *cum = blk + GC_WS_CUM;
        const int t0 = c * GC_C;
        const float cumC = cum[GC_C - 1];
        {   // W S and Q' S for this tile
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> aw, aq;
            wmma::fill_fragment(aw, 0.0f);
            wmma::fill_fragment(aq, 0.0f);
            for (int k = 0; k < GC_D; k += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a1, a2;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                wmma::load_matrix_sync(a1, W + mt * 16 * GC_D + k, GC_D);
                wmma::load_matrix_sync(a2, Qp + mt * 16 * GC_D + k, GC_D);
                wmma::load_matrix_sync(b, S + k * 32 + nt * 16, 32);
                wg_mma3x(aw, a1, b);
                wg_mma3x(aq, a2, b);
            }
            wmma::store_matrix_sync(Dm + mt * 16 * 32 + nt * 16, aw, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(Tq + mt * 16 * 32 + nt * 16, aq, 32, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = mt * 16 + (e >> 4), cc = nt * 16 + (e & 15);
                const float d = U[r * GC_D + c0 + cc] - Dm[r * 32 + cc];
                Dm[r * 32 + cc] = d;
                D2[r * 32 + cc] = d * expf(cumC - cum[r]);
            }
        }
        __syncthreads();
        {   // O = Q' S + P D
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> o;
            wmma::load_matrix_sync(o, Tq + mt * 16 * 32 + nt * 16, 32, wmma::mem_row_major);
            for (int l = 0; l < (mt + 1) * 16; l += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                wmma::load_matrix_sync(a, P + mt * 16 * GC_C + l, GC_C);
                wmma::load_matrix_sync(b, Dm + l * 32 + nt * 16, 32);
                wg_mma3x(o, a, b);
            }
            wmma::store_matrix_sync(Tq + mt * 16 * 32 + nt * 16, o, 32, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = mt * 16 + (e >> 4), cc = nt * 16 + (e & 15);
                if (t0 + r < nseg)
                    obuf[(size_t)(t0 + r) * nvh * GC_D + (size_t)h * GC_D + c0 + cc] = Tq[r * 32 + cc];
            }
        }
        {   // S = e^cumC S + K'^T D2: 8 x 2 tiles, two per warp
            const float eC = expf(cumC);
            for (int tile = warp; tile < 16; tile += 8) {
                const int km = tile >> 1, kn = tile & 1;
                wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
                wmma::load_matrix_sync(acc, S + km * 16 * 32 + kn * 16, 32, wmma::mem_row_major);
#pragma unroll
                for (int i = 0; i < acc.num_elements; ++i) acc.x[i] *= eC;
                for (int l = 0; l < GC_C; l += 8) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                    wmma::load_matrix_sync(a, Kt + l * GC_D + km * 16, GC_D);
                    wmma::load_matrix_sync(b, D2 + l * 32 + kn * 16, 32);
                    wg_mma3x(acc, a, b);
                }
                wmma::store_matrix_sync(S + km * 16 * 32 + kn * 16, acc, 32, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }
    for (int e = tid; e < GC_D * 32; e += 256) st[(size_t)(e >> 5) * GC_D + (e & 31)] = S[e];
#endif
}

static float *g_gc_ws = NULL;
static size_t g_gc_wscap = 0;

// Whether the chunked scan takes this shape (and the card has its workspace).
// WEAVER_GDN_CHUNK=0 turns it off.
static bool wg_gdn_chunk_ok(int dk, int dv, int cd, int nkh, int nvh) {
    if (g_sm < 80) return false;  // its scan runs on TF32 tensor cores
    const char *env = getenv("WEAVER_GDN_CHUNK");  // read per call: tests flip it
    const bool on = !(env && env[0] == '0');
    if (!on || dk != GC_D || dv != GC_D || (cd & 3) || nkh <= 0 || nvh % nkh) return false;
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(wg_gdn_chunk_prep, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)GC_PREP_SMEM) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr = true;
    }
    const size_t need = (size_t)nvh * (GC_SEG / GC_C) * GC_WS * sizeof(float);
    if (g_gc_wscap < need) {
        if (g_gc_ws) cudaFree(g_gc_ws);
        g_gc_ws = NULL;
        g_gc_wscap = 0;
        if (cudaMalloc(&g_gc_ws, need) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        g_gc_wscap = need;
    }
    return true;
}

// Raw S^T q for n tokens into obuf, `state` advanced. `glog` is the log decay.
static void wg_gdn_chunk_run(const float *cbuf, const float *beta, const float *glog, float *obuf,
                             float *state, int n, int cd, int nkh, int nvh, cudaStream_t st) {
    const bool timing = getenv("WEAVER_GDN_TIMING") != NULL;
    cudaEvent_t e[3];
    if (timing) {
        for (int i = 0; i < 3; ++i) cudaEventCreate(&e[i]);
    }
    float tp = 0, ts = 0;
    for (int t = 0; t < n; t += GC_SEG) {
        const int ns = min(GC_SEG, n - t), nch = (ns + GC_C - 1) / GC_C;
        if (timing) cudaEventRecord(e[0], st);
        wg_gdn_chunk_prep<<<dim3((unsigned)nch, (unsigned)nvh), 256, GC_PREP_SMEM, st>>>(
            cbuf + (size_t)t * cd, beta + (size_t)t * nvh, glog + (size_t)t * nvh, g_gc_ws, ns, cd,
            nkh, nvh);
        if (timing) cudaEventRecord(e[1], st);
        wg_gdn_chunk_scan<<<(unsigned)(nvh * 4), 256, GC_SCAN_SMEM, st>>>(
            g_gc_ws, obuf + (size_t)t * nvh * GC_D, state, ns, nvh, nch);
        if (timing) {
            cudaEventRecord(e[2], st);
            cudaEventSynchronize(e[2]);
            float a, b;
            cudaEventElapsedTime(&a, e[0], e[1]);
            cudaEventElapsedTime(&b, e[1], e[2]);
            tp += a;
            ts += b;
        }
    }
    if (timing) {
        fprintf(stderr, "GDNCHUNK n %d prep %.3f scan %.3f ms\n", n, tp, ts);
        for (int i = 0; i < 3; ++i) cudaEventDestroy(e[i]);
    }
}

// The prefill output gate: silu(z) (0) or sigmoid(z) (1), set per call by the
// GatedDeltaNet layer from its config (`output_gate_type`).
static int g_gdn_sig = 0;
extern "C" void wg_set_gdn_sig(int sig) { g_gdn_sig = sig; }

// zo = rmsnorm(o) * norm * act(z), one warp per (t, value head).
__global__ void wg_gdn_out_k(const float *__restrict__ obuf, float *__restrict__ zo,
                             const float *__restrict__ norm, int n, int nvh, int dv, float eps, int sig) {
    const long w = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= (long)n * nvh) return;
    const float *o = obuf + w * dv;
    float *z = zo + w * dv;
    float ss = 0.0f;
    for (int i = lane; i < dv; i += 32) ss += o[i] * o[i];
    ss = wg_warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)dv + eps);
    for (int i = lane; i < dv; i += 32)
        z[i] = o[i] * inv * norm[i] * (sig ? 1.0f / (1.0f + expf(-z[i])) : wg_silu(z[i]));
}

// --- flash attention for prefill -------------------------------------------------
//
// Block = (64 query vectors, one KV head); a query vector is (row r, head i of
// the group), m = r * group + i, so the heads sharing a KV head share every K/V
// tile the block loads. Four warps, 16 vectors each; keys in tiles of 32.
// S = Q K^T and O += P V on `mma.sync.m16n8k16` (fp16 in, f32 accumulate);
// Q is pre-multiplied by scale * log2(e) so the softmax is exp2.
//
// The running (m, l, O) per vector is read from and written back to global
// memory, so one launch covers one segment of the cache and the next segment
// continues where it stopped. Numerics: fp16 Q, K, V and P (~2^-11 relative
// each), f32 everywhere else.

__device__ __forceinline__ float wg_ldkv(const float *p) { return *p; }
__device__ __forceinline__ float wg_ldkv(const __half *p) { return __half2float(*p); }
__device__ __forceinline__ float wg_ldkv(const uint16_t *p) {
    return __uint_as_float(((unsigned int)*p) << 16);
}

// One K or V element at `off` (elements from the segment start). The 8-bit
// mirror stores a code per element and a bf16 scale per 32 consecutive
// elements of a row, `[pos][nkv][hd/32]`, so `off >> 5` is the scale's index.
template <typename KT>
__device__ __forceinline__ float wg_fa_ld(const KT *p, const uint16_t *, long off) {
    return wg_ldkv(p + off);
}
template <>
__device__ __forceinline__ float wg_fa_ld<int8_t>(const int8_t *p, const uint16_t *s, long off) {
    return (float)p[off] * __uint_as_float(((unsigned int)s[off >> 5]) << 16);
}

// Eight consecutive K or V elements at `off` (a multiple of 8, from the
// segment start) as eight fp16 values packed in a uint4: one vector load per
// eight elements instead of eight scalar ones. At 8 bits an 8-aligned run never
// crosses a 32-element scale block, so it takes one scale.
__device__ __forceinline__ uint32_t wg_f2h2(float a, float b) {
    return wg_h2bits(__floats2half2_rn(a, b));
}
template <typename KT>
__device__ __forceinline__ uint4 wg_fa_ld8(const KT *p, const uint16_t *s, long off);
template <>
__device__ __forceinline__ uint4 wg_fa_ld8<float>(const float *p, const uint16_t *, long off) {
    const float4 a = *(const float4 *)(p + off), b = *(const float4 *)(p + off + 4);
    return make_uint4(wg_f2h2(a.x, a.y), wg_f2h2(a.z, a.w), wg_f2h2(b.x, b.y), wg_f2h2(b.z, b.w));
}
template <>
__device__ __forceinline__ uint4 wg_fa_ld8<__half>(const __half *p, const uint16_t *, long off) {
    return *(const uint4 *)(p + off);
}
template <>
__device__ __forceinline__ uint4 wg_fa_ld8<uint16_t>(const uint16_t *p, const uint16_t *,
                                                     long off) {
    const uint4 v = *(const uint4 *)(p + off);
    return make_uint4(wg_bf2h2(v.x), wg_bf2h2(v.y), wg_bf2h2(v.z), wg_bf2h2(v.w));
}
// WEAVER_FA_DEQ=0 selects the original float-multiply widening (A/B and the
// fallback for scales an fp16 cannot hold exactly).
static __device__ int g_fa_slow_deq = 0;
template <>
__device__ __forceinline__ uint4 wg_fa_ld8<int8_t>(const int8_t *p, const uint16_t *s, long off) {
    const uint2 v = *(const uint2 *)(p + off);
    const float sc = __uint_as_float(((unsigned int)s[off >> 5]) << 16);
    if (sc >= 6.2e-5f && sc <= 6.0e4f && !g_fa_slow_deq) {
        // Exact int8 -> fp16: (x ^ 0x80) is x + 128 unsigned; OR it under the
        // 0x6400 exponent (1024 + u), subtract 1152, multiply by the scale
        // once. Same single rounding as the float path whenever the scale is a
        // normal fp16 (a bf16 scale then converts exactly).
        const __half2 sc2 = __half2half2(__float2half_rn(sc));
        const __half2 bias = __float2half2_rn(1152.0f);
        auto cv = [&](unsigned int w, unsigned int sel) {
            const unsigned int h = __byte_perm(w ^ 0x80808080u, 0x64646464u, sel);
            return wg_h2bits(__hmul2(__hsub2(*(const __half2 *)&h, bias), sc2));
        };
        return make_uint4(cv(v.x, 0x5140u), cv(v.x, 0x5342u), cv(v.y, 0x5140u), cv(v.y, 0x5342u));
    }
    auto b = [&](unsigned int w, int j) { return (float)(signed char)((w >> (8 * j)) & 0xFFu) * sc; };
    return make_uint4(wg_f2h2(b(v.x, 0), b(v.x, 1)), wg_f2h2(b(v.x, 2), b(v.x, 3)),
                      wg_f2h2(b(v.y, 0), b(v.y, 1)), wg_f2h2(b(v.y, 2), b(v.y, 3)));
}

// B fragments of P.V straight from a row-major [key][dim] tile: ldmatrix with
// .trans hands each thread the (key pair, dim) layout mma.m16n8k16 wants, so V
// is stored as it arrives and never transposed through shared memory.
__device__ __forceinline__ void wg_ldsm_x2_trans(uint32_t &b0, uint32_t &b1, const __half *p) {
    const unsigned int a = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(a));
}

// Four 8x8 b16 matrices in one instruction; lane l supplies the address of
// row (l & 7) of matrix (l >> 3), and each thread gets the mma fragment layout.
__device__ __forceinline__ void wg_ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2,
                                           uint32_t &r3, const __half *p) {
    const unsigned int a = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

#define FA_BM 64
#define FA_BN 32

// 8- and 16-bit mirrors are double-buffered: the next tile's raw bytes (and,
// at 8 bits, its scales) arrive by cp.async while this tile computes, then are
// widened to fp16 shared-to-shared. A raw f32 tile does not fit beside the
// rest at head_dim 256, so f32 (short contexts only) loads directly.
template <typename KT>
__host__ __device__ constexpr bool wg_fa_pipe() {
    return sizeof(KT) <= 2;
}

template <int HD, typename KT>
constexpr int wg_fa_smem() {
    return (FA_BM * (HD + 8) + 2 * FA_BN * (HD + 8)) * 2 +
           (wg_fa_pipe<KT>() ? 2 * FA_BN * HD * (int)sizeof(KT) + 2 * FA_BN * (HD / 32) * 2 : 0);
}

__device__ __forceinline__ void wg_cp_async(void *smem, const void *gmem, int bytes, bool pred) {
#if WG_SM75
    // A predicated-off `cp.async` zero-fills; so does this.
    if (bytes == 16) {
        *(uint4 *)smem = pred ? *(const uint4 *)gmem : make_uint4(0, 0, 0, 0);
    } else if (bytes == 8) {
        *(uint2 *)smem = pred ? *(const uint2 *)gmem : make_uint2(0, 0);
    } else {
        *(unsigned *)smem = pred ? *(const unsigned *)gmem : 0u;
    }
    return;
#endif
    const unsigned int sa = (unsigned int)__cvta_generic_to_shared(smem);
    const int sz = pred ? bytes : 0;
    if (bytes == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(sz));
    } else if (bytes == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(sz));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(sa), "l"(gmem), "r"(sz));
    }
}
__device__ __forceinline__ void wg_cp_commit() {
#if !WG_SM75
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void wg_cp_wait_all() {
#if !WG_SM75
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// SPLIT = 1: 8 warps. Warp w serves query rows (w & 3) * 16 and the key half
// (w >> 2) of every 32-key tile; the two halves keep separate online-softmax
// state and are merged once, through shared memory, after the last tile. Same
// shared memory as SPLIT = 0, twice the warps per SM to hide the ldmatrix,
// softmax and sync latency that one warp per scheduler leaves exposed.
template <int HD, typename KT, int SPLIT>
__global__ __launch_bounds__(SPLIT ? 256 : 128) void wg_fa_prefill(
    const float *__restrict__ q, const KT *__restrict__ kseg, const KT *__restrict__ vseg,
    const uint16_t *__restrict__ kss, const uint16_t *__restrict__ vss,
    float *__restrict__ oacc, float *__restrict__ mrow, float *__restrict__ lrow, int nq,
    int qpos0, int nh, int nkv, int group, int stride, int seg0, int seglen, float qscale,
    int first) {
    extern __shared__ __align__(16) unsigned char wg_fa_sm[];
    constexpr int NT = SPLIT ? 256 : 128;
    constexpr int NN = SPLIT ? 2 : 4;  // 8-key n-tiles per warp per 32-key tile
    constexpr int LDQ = HD + 8;
    __half *Qs = (__half *)wg_fa_sm;
    __half *Ks = Qs + FA_BM * LDQ;
    __half *Vs = Ks + FA_BN * LDQ;
    constexpr bool PIPE = wg_fa_pipe<KT>();
    // Raw staging (PIPE only): K codes | V codes | K scales | V scales.
    KT *Kr = (KT *)(Vs + FA_BN * LDQ);
    KT *Vr = Kr + FA_BN * HD;
    uint16_t *Ksr = (uint16_t *)(Vr + FA_BN * HD);
    uint16_t *Vsr = Ksr + FA_BN * (HD / 32);
    constexpr bool I8 = sizeof(KT) == 1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wq = warp & 3, hh = SPLIT ? (warp >> 2) : 0;
    const int kvh = blockIdx.y;
    const int mv0 = blockIdx.x * FA_BM;
    const int nvec = nq * group;
    const float NEG = __int_as_float(0xff800000);

    for (int i = tid; i < FA_BM * HD; i += NT) {
        const int mm = i / HD, d = i % HD, m = mv0 + mm;
        float val = 0.0f;
        if (m < nvec) {
            const int r = m / group, h = kvh * group + m % group;
            val = q[(long)r * nh * stride + (long)h * stride + d] * qscale;
        }
        Qs[mm * LDQ + d] = __float2half_rn(val);
    }

    const int mA = mv0 + wq * 16 + g, mB = mA + 8;
    const bool vA = mA < nvec, vB = mB < nvec;
    const int posA = qpos0 + (vA ? mA / group : 0), posB = qpos0 + (vB ? mB / group : 0);
    const long gA = vA ? ((long)(mA / group) * nh + kvh * group + mA % group) : 0;
    const long gB = vB ? ((long)(mB / group) * nh + kvh * group + mB % group) : 0;

    float o[HD / 8][4];
    float mxa = NEG, mxb = NEG, la = 0.0f, lb = 0.0f;
    if (first || hh == 1) {
#pragma unroll
        for (int nt = 0; nt < HD / 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    } else {
#pragma unroll
        for (int nt = 0; nt < HD / 8; ++nt) {
            const int d = nt * 8 + 2 * tig;
            o[nt][0] = vA ? oacc[gA * HD + d] : 0.0f;
            o[nt][1] = vA ? oacc[gA * HD + d + 1] : 0.0f;
            o[nt][2] = vB ? oacc[gB * HD + d] : 0.0f;
            o[nt][3] = vB ? oacc[gB * HD + d + 1] : 0.0f;
        }
        if (vA) {
            mxa = mrow[gA];
            la = lrow[gA];
        }
        if (vB) {
            mxb = mrow[gB];
            lb = lrow[gB];
        }
    }

    const int last = (mv0 + FA_BM - 1 < nvec) ? mv0 + FA_BM - 1 : nvec - 1;
    const int rmaxpos = qpos0 + last / group;
    const int kend = (seg0 + seglen < rmaxpos + 1) ? seg0 + seglen : rmaxpos + 1;

    // Issue the raw bytes of the tile at `kt` into the staging area.
    auto stage = [&](int kt) {
        constexpr int RB = HD * (int)sizeof(KT);  // bytes per key row
        constexpr int CH = RB / 16;               // 16-byte chunks per row
        for (int i = tid; i < FA_BN * CH; i += NT) {
            const int kk = i / CH, c = i % CH, t = kt + kk;
            const bool ok = t < kend;
            const long row = ok ? ((long)(t - seg0) * nkv + kvh) : 0;
            wg_cp_async((char *)(Kr + kk * HD) + c * 16, (const char *)(kseg + row * HD) + c * 16,
                        16, ok);
            wg_cp_async((char *)(Vr + kk * HD) + c * 16, (const char *)(vseg + row * HD) + c * 16,
                        16, ok);
        }
        if (I8) {
            constexpr int SB = (HD / 32) * 2;  // scale bytes per key row
            constexpr int SC = SB >= 16 ? 16 : SB;
            constexpr int SN = SB / SC;
            for (int i = tid; i < FA_BN * SN; i += NT) {
                const int kk = i / SN, c = i % SN, t = kt + kk;
                const bool ok = t < kend;
                const long row = ok ? ((long)(t - seg0) * nkv + kvh) : 0;
                wg_cp_async((char *)(Ksr + kk * (HD / 32)) + c * SC,
                            (const char *)(kss + row * (HD / 32)) + c * SC, SC, ok);
                wg_cp_async((char *)(Vsr + kk * (HD / 32)) + c * SC,
                            (const char *)(vss + row * (HD / 32)) + c * SC, SC, ok);
            }
        }
        wg_cp_commit();
    };
    if (PIPE && seg0 < kend) stage(seg0);
    __syncthreads();

    for (int kt = seg0; kt < kend; kt += FA_BN) {
        if (PIPE) {
            wg_cp_wait_all();
            __syncthreads();
            // Widen the staged tile to fp16; zero-filled rows past `kend` widen to 0.
            for (int i = tid; i < FA_BN * HD / 8; i += NT) {
                const int kk = i / (HD / 8), d = (i % (HD / 8)) * 8;
                const long off = (long)kk * HD + d;
                *(uint4 *)(Ks + kk * LDQ + d) = wg_fa_ld8(Kr, Ksr, off);
                *(uint4 *)(Vs + kk * LDQ + d) = wg_fa_ld8(Vr, Vsr, off);
            }
            __syncthreads();
            if (kt + FA_BN < kend) stage(kt + FA_BN);
        } else {
            for (int i = tid; i < FA_BN * HD / 8; i += NT) {
                const int kk = i / (HD / 8), d = (i % (HD / 8)) * 8, t = kt + kk;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
                if (t < kend) {
                    const long off = (long)(t - seg0) * nkv * HD + (long)kvh * HD + d;
                    kv = wg_fa_ld8(kseg, kss, off);
                    vv = wg_fa_ld8(vseg, vss, off);
                }
                *(uint4 *)(Ks + kk * LDQ + d) = kv;
                *(uint4 *)(Vs + kk * LDQ + d) = vv;
            }
            __syncthreads();
        }

        float s[NN][4];
#pragma unroll
        for (int nt = 0; nt < NN; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        // Q fragments: rows of this warp's 16 vectors, columns kk and kk+8.
        // K fragments two key tiles at a time: keys (nt, nt+1) x dims (kk, kk+8).
        const __half *qa = Qs + (wq * 16 + (lane & 15)) * LDQ + ((lane >> 4) << 3);
        const int krow = (lane & 7) + ((lane >> 4) << 3), kcol = ((lane >> 3) & 1) << 3;
#pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            uint32_t a[4];
            wg_ldsm_x4(a[0], a[1], a[2], a[3], qa + kk);
#pragma unroll
            for (int nt = 0; nt < NN; nt += 2) {
                uint32_t b0[2], b1[2];
                wg_ldsm_x4(b0[0], b0[1], b1[0], b1[1], Ks + (hh * 16 + nt * 8 + krow) * LDQ + kk + kcol);
                wg_mma16816(s[nt], a, b0);
                wg_mma16816(s[nt + 1], a, b1);
            }
        }

        float ma = NEG, mb = NEG;
#pragma unroll
        for (int nt = 0; nt < NN; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = kt + hh * 16 + nt * 8 + 2 * tig + (e & 1);
                const bool lo = e < 2;
                const bool ok = (lo ? vA : vB) && key <= (lo ? posA : posB) && key < kend;
                if (!ok) s[nt][e] = NEG;
            }
            ma = fmaxf(ma, fmaxf(s[nt][0], s[nt][1]));
            mb = fmaxf(mb, fmaxf(s[nt][2], s[nt][3]));
        }
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
        const float na = fmaxf(mxa, ma), nb = fmaxf(mxb, mb);
        const float ca = (na == NEG) ? 1.0f : exp2f(mxa - na);
        const float cb = (nb == NEG) ? 1.0f : exp2f(mxb - nb);
        float sa = 0.0f, sb = 0.0f;
#pragma unroll
        for (int nt = 0; nt < NN; ++nt) {
            s[nt][0] = (s[nt][0] == NEG) ? 0.0f : exp2f(s[nt][0] - na);
            s[nt][1] = (s[nt][1] == NEG) ? 0.0f : exp2f(s[nt][1] - na);
            s[nt][2] = (s[nt][2] == NEG) ? 0.0f : exp2f(s[nt][2] - nb);
            s[nt][3] = (s[nt][3] == NEG) ? 0.0f : exp2f(s[nt][3] - nb);
            sa += s[nt][0] + s[nt][1];
            sb += s[nt][2] + s[nt][3];
        }
        sa += __shfl_xor_sync(0xffffffffu, sa, 1);
        sa += __shfl_xor_sync(0xffffffffu, sa, 2);
        sb += __shfl_xor_sync(0xffffffffu, sb, 1);
        sb += __shfl_xor_sync(0xffffffffu, sb, 2);
        la = la * ca + sa;
        lb = lb * cb + sb;
        mxa = na;
        mxb = nb;
        // Once a row's running max settles (most tiles after the first few),
        // its correction is exactly 1 and the HD/2 multiplies change nothing;
        // skip them when the whole warp agrees. Bit-identical either way.
        if (!__all_sync(0xffffffffu, ca == 1.0f && cb == 1.0f)) {
#pragma unroll
            for (int nt = 0; nt < HD / 8; ++nt) {
                o[nt][0] *= ca;
                o[nt][1] *= ca;
                o[nt][2] *= cb;
                o[nt][3] *= cb;
            }
        }
#pragma unroll
        for (int kb = 0; kb < NN / 2; ++kb) {
            const int k2 = SPLIT ? hh : kb;
            uint32_t a[4];
            a[0] = wg_h2bits(__floats2half2_rn(s[2 * kb][0], s[2 * kb][1]));
            a[1] = wg_h2bits(__floats2half2_rn(s[2 * kb][2], s[2 * kb][3]));
            a[2] = wg_h2bits(__floats2half2_rn(s[2 * kb + 1][0], s[2 * kb + 1][1]));
            a[3] = wg_h2bits(__floats2half2_rn(s[2 * kb + 1][2], s[2 * kb + 1][3]));
#pragma unroll
            for (int nt = 0; nt < HD / 8; ++nt) {
                uint32_t b[2];
                wg_ldsm_x2_trans(b[0], b[1], Vs + (k2 * 16 + (lane & 15)) * LDQ + nt * 8);
                wg_mma16816(o[nt], a, b);
            }
        }
        __syncthreads();
    }

    if (SPLIT) {
        // Merge the key halves: warps with hh == 1 park (o, m, l) in the (now
        // idle) tile memory, their partners fold it in and write.
        float *mb = (float *)wg_fa_sm;
        float *stt = mb + 4 * (HD / 2) * 32;
        __syncthreads();
        if (hh == 1) {
#pragma unroll
            for (int nt = 0; nt < HD / 8; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) mb[((wq * (HD / 2)) + nt * 4 + j) * 32 + lane] = o[nt][j];
            stt[(wq * 4 + 0) * 32 + lane] = mxa;
            stt[(wq * 4 + 1) * 32 + lane] = mxb;
            stt[(wq * 4 + 2) * 32 + lane] = la;
            stt[(wq * 4 + 3) * 32 + lane] = lb;
        }
        __syncthreads();
        if (hh == 1) return;
        const float m2a = stt[(wq * 4 + 0) * 32 + lane], m2b = stt[(wq * 4 + 1) * 32 + lane];
        const float l2a = stt[(wq * 4 + 2) * 32 + lane], l2b = stt[(wq * 4 + 3) * 32 + lane];
        const float ma_ = fmaxf(mxa, m2a), mb_ = fmaxf(mxb, m2b);
        const float c1a = (mxa == NEG) ? 0.0f : exp2f(mxa - ma_), c2a = (m2a == NEG) ? 0.0f : exp2f(m2a - ma_);
        const float c1b = (mxb == NEG) ? 0.0f : exp2f(mxb - mb_), c2b = (m2b == NEG) ? 0.0f : exp2f(m2b - mb_);
#pragma unroll
        for (int nt = 0; nt < HD / 8; ++nt) {
            o[nt][0] = o[nt][0] * c1a + mb[((wq * (HD / 2)) + nt * 4 + 0) * 32 + lane] * c2a;
            o[nt][1] = o[nt][1] * c1a + mb[((wq * (HD / 2)) + nt * 4 + 1) * 32 + lane] * c2a;
            o[nt][2] = o[nt][2] * c1b + mb[((wq * (HD / 2)) + nt * 4 + 2) * 32 + lane] * c2b;
            o[nt][3] = o[nt][3] * c1b + mb[((wq * (HD / 2)) + nt * 4 + 3) * 32 + lane] * c2b;
        }
        la = la * c1a + l2a * c2a;
        lb = lb * c1b + l2b * c2b;
        mxa = ma_;
        mxb = mb_;
    }
#pragma unroll
    for (int nt = 0; nt < HD / 8; ++nt) {
        const int d = nt * 8 + 2 * tig;
        if (vA) {
            oacc[gA * HD + d] = o[nt][0];
            oacc[gA * HD + d + 1] = o[nt][1];
        }
        if (vB) {
            oacc[gB * HD + d] = o[nt][2];
            oacc[gB * HD + d + 1] = o[nt][3];
        }
    }
    if (tig == 0) {
        if (vA) {
            mrow[gA] = mxa;
            lrow[gA] = la;
        }
        if (vB) {
            mrow[gB] = mxb;
            lrow[gB] = lb;
        }
    }
}

// out[(r*nh + h)*hd + d] = O / l, gated by sigmoid(q's second half). In place.
__global__ void wg_fa_finish(float *__restrict__ oacc, const float *__restrict__ lrow,
                             const float *__restrict__ q, int nq, int nh, int hd, int stride,
                             int gated) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long total = (long)nq * nh * hd;
    if (i >= total) return;
    const long v = i / hd;
    const int d = (int)(i % hd);
    const int r = (int)(v / nh), h = (int)(v % nh);
    const float l = lrow[v];
    float o = (l > 0.0f) ? oacc[i] / l : 0.0f;
    if (gated) {
        const float gt = q[(long)r * nh * stride + (long)h * stride + hd + d];
        o *= 1.0f / (1.0f + expf(-gt));
    }
    oacc[i] = o;
}

// `dev`: `k_host`/`v_host` (and the 8-bit scales) are already on the card —
// the layer's KV mirror — and are read in place as one segment. Otherwise they
// are host buffers, streamed through `seg`-position segments.
template <int HD, typename KT>
static int wg_fa_run(const float *q_host, int n, int qpos0, const KT *k_host, const KT *v_host,
                     const uint16_t *ks_dev, const uint16_t *vs_dev, int dev, int nh, int nkv,
                     int stride, float scale, int gated, float *out_host, int qsub, int seg,
                     int q_dev = 0, int out_dev = 0) {
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(wg_fa_prefill<HD, KT, 0>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 wg_fa_smem<HD, KT>()) != cudaSuccess ||
            cudaFuncSetAttribute(wg_fa_prefill<HD, KT, 1>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 wg_fa_smem<HD, KT>()) != cudaSuccess) {
            // More than this card allows (head size 256 on sm_75). Clear the
            // error: left pending, the caller's next launch would report it.
            cudaGetLastError();
            return -1;
        }
        attr = true;
    }
    const int group = nh / nkv;
    const size_t qrow = (size_t)nh * stride, orow = (size_t)nh * HD, kvrow = (size_t)nkv * HD;
    // The same four buffers the GDN scan grew (q | out, m, l | K seg | V seg),
    // so a hybrid model's attention layers borrow no VRAM of their own: on a
    // card whose expert cache leaves ~250 MiB, a fifth allocation is the one
    // that fails.
    if ((!q_dev && PF_GROW(g_pf_a, g_pf_acap, (size_t)qsub * qrow * sizeof(float))) ||
        PF_GROW(g_pf_b, g_pf_bcap, ((size_t)qsub * orow + (size_t)qsub * nh * 2) * sizeof(float))) {
        return -1;
    }
    if (!dev && (PF_GROW(g_pf_c, g_pf_ccap, (size_t)seg * kvrow * sizeof(KT)) ||
                 PF_GROW(g_pf_d, g_pf_dcap, (size_t)seg * kvrow * sizeof(KT)))) {
        return -1;
    }
    void *kbuf = g_pf_c, *vbuf = g_pf_d;
    const float qscale = scale * 1.4426950408889634f;
    for (int r0 = 0; r0 < n; r0 += qsub) {
        const int nq = (n - r0 < qsub) ? n - r0 : qsub;
        const int p0 = qpos0 + r0;
        // `q_dev`: the queries are already on the card (a device-resident
        // layer); read them in place instead of uploading.
        const float *qd = q_dev ? q_host + (size_t)r0 * qrow : g_pf_a;
        if (!q_dev && cudaMemcpyAsync(g_pf_a, q_host + (size_t)r0 * qrow,
                                      (size_t)nq * qrow * sizeof(float), cudaMemcpyHostToDevice,
                                      g_stream) != cudaSuccess) {
            return -1;
        }
        float *mrow = g_pf_b + (size_t)qsub * orow, *lrow = mrow + (size_t)qsub * nh;
        const int kmax = p0 + nq;  // keys [0, kmax)
        dim3 grid((unsigned)((nq * group + FA_BM - 1) / FA_BM), (unsigned)nkv);
        const int sg = dev ? kmax : seg;
        static const bool fa_timing = getenv("WEAVER_FA_TIMING") != NULL;
        cudaEvent_t fe0, fe1;
        if (fa_timing) {
            cudaEventCreate(&fe0);
            cudaEventCreate(&fe1);
            cudaEventRecord(fe0, g_stream);
        }
        {   // A/B switch for the int8 widening, read per call (tests flip it)
            const char *e = getenv("WEAVER_FA_DEQ");
            const int want = (e && e[0] == '0') ? 1 : 0;
            static int have = -1;
            if (want != have) {
                cudaMemcpyToSymbolAsync(g_fa_slow_deq, &want, sizeof(int), 0,
                                        cudaMemcpyHostToDevice, g_stream);
                cudaStreamSynchronize(g_stream);
                have = want;
            }
        }
        // WEAVER_FA_SPLIT=0 keeps the 4-warp kernel (A/B); read per call.
        const char *fsp = getenv("WEAVER_FA_SPLIT");
        const bool fa_split = !(fsp && fsp[0] == '0');
        for (int s0 = 0; s0 < kmax; s0 += sg) {
            const int sl = (kmax - s0 < sg) ? kmax - s0 : sg;
            const uint16_t *kss = NULL, *vss = NULL;
            if (dev) {
                kbuf = (void *)(k_host + (size_t)s0 * kvrow);
                vbuf = (void *)(v_host + (size_t)s0 * kvrow);
                if (ks_dev) kss = ks_dev + (size_t)s0 * kvrow / 32;
                if (vs_dev) vss = vs_dev + (size_t)s0 * kvrow / 32;
            } else if (cudaMemcpyAsync(kbuf, k_host + (size_t)s0 * kvrow,
                                (size_t)sl * kvrow * sizeof(KT), cudaMemcpyHostToDevice,
                                g_stream) != cudaSuccess ||
                cudaMemcpyAsync(vbuf, v_host + (size_t)s0 * kvrow,
                                (size_t)sl * kvrow * sizeof(KT), cudaMemcpyHostToDevice,
                                g_stream) != cudaSuccess) {
                return -1;
            }
            if (fa_split) {
                wg_fa_prefill<HD, KT, 1><<<grid, 256, wg_fa_smem<HD, KT>(), g_stream>>>(
                    qd, (const KT *)kbuf, (const KT *)vbuf, kss, vss, g_pf_b, mrow, lrow, nq, p0,
                    nh, nkv, group, stride, s0, sl, qscale, s0 == 0);
            } else {
                wg_fa_prefill<HD, KT, 0><<<grid, 128, wg_fa_smem<HD, KT>(), g_stream>>>(
                    qd, (const KT *)kbuf, (const KT *)vbuf, kss, vss, g_pf_b, mrow, lrow, nq, p0,
                    nh, nkv, group, stride, s0, sl, qscale, s0 == 0);
            }
        }
        if (fa_timing) {
            cudaEventRecord(fe1, g_stream);
            cudaEventSynchronize(fe1);
            float ms;
            cudaEventElapsedTime(&ms, fe0, fe1);
            fprintf(stderr, "FATIME nq %d kmax %d %.3f ms\n", nq, kmax, ms);
            cudaEventDestroy(fe0);
            cudaEventDestroy(fe1);
        }
        const long total = (long)nq * nh * HD;
        wg_fa_finish<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>(
            g_pf_b, lrow, qd, nq, nh, HD, stride, gated);
        if (cudaMemcpyAsync(out_host + (size_t)r0 * orow, g_pf_b, (size_t)total * sizeof(float),
                            out_dev ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost,
                            g_stream) != cudaSuccess) {
            return -1;
        }
        if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    }
    return 0;
}

template <int HD>
static int wg_fa_dispatch(const float *q, int n, int qpos0, const void *k, const void *v,
                          const void *ks, const void *vs, int dev, int kvtype, int nh, int nkv,
                          int stride, float scale, int gated, float *out, int qsub, int seg,
                          int q_dev = 0, int out_dev = 0) {
    const uint16_t *kss = (const uint16_t *)ks, *vss = (const uint16_t *)vs;
    switch (kvtype) {
        case 0:
            return wg_fa_run<HD, float>(q, n, qpos0, (const float *)k, (const float *)v, kss, vss,
                                        dev, nh, nkv, stride, scale, gated, out, qsub, seg, q_dev, out_dev);
        case 1:
            return wg_fa_run<HD, __half>(q, n, qpos0, (const __half *)k, (const __half *)v, kss,
                                         vss, dev, nh, nkv, stride, scale, gated, out, qsub, seg, q_dev, out_dev);
        case 2:
            return wg_fa_run<HD, uint16_t>(q, n, qpos0, (const uint16_t *)k, (const uint16_t *)v,
                                           kss, vss, dev, nh, nkv, stride, scale, gated, out, qsub,
                                           seg, q_dev, out_dev);
        case 3:
            // 8-bit lives only in the mirror: there is no host stream for it.
            if (!dev || !kss || !vss) return -2;
            return wg_fa_run<HD, int8_t>(q, n, qpos0, (const int8_t *)k, (const int8_t *)v, kss,
                                         vss, dev, nh, nkv, stride, scale, gated, out, qsub, seg, q_dev, out_dev);
    }
    return -2;
}

// Shared memory the prefill attention needs at this head size and KV width,
// against what one block may have on this card (`sharedMemPerBlockOptin`:
// 64 KB on sm_75, 99 KB on sm_86/89, 227 KB on sm_90). Asked before a layer
// appends anything: past the append there is no way back to the host path.
template <int HD>
static size_t wg_fa_need(int kvtype) {
    switch (kvtype) {
        case 0: return wg_fa_smem<HD, float>();
        case 1: return wg_fa_smem<HD, __half>();
        case 2: return wg_fa_smem<HD, uint16_t>();
        case 3: return wg_fa_smem<HD, int8_t>();
        default: return (size_t)-1;
    }
}

extern "C" int wg_fa_fits(int hd, int kvtype) {
    const size_t need = hd == 64    ? wg_fa_need<64>(kvtype)
                        : hd == 128 ? wg_fa_need<128>(kvtype)
                        : hd == 256 ? wg_fa_need<256>(kvtype)
                                    : (size_t)-1;
    return g_smem_optin == 0 || need <= g_smem_optin;
}

extern "C" {

// `out[t*rows + r] = w[r] . x[t]`, f32 weights uploaded for the call.
int wg_sgemm_host(const float *w_host, int rows, int cols, const float *x_host, int n,
                  float *out_host) {
    if (rows <= 0 || cols <= 0 || n <= 0) return -2;
    if (wg_streams() != 0) return -1;
    const size_t wn = (size_t)rows * cols, xn = (size_t)n * cols, on = (size_t)n * rows;
    if (PF_GROW(g_pf_d, g_pf_dcap, wn * sizeof(float)) ||
        PF_GROW(g_pf_a, g_pf_acap, xn * sizeof(float)) ||
        PF_GROW(g_pf_b, g_pf_bcap, on * sizeof(float))) {
        return -1;
    }
    if (cudaMemcpyAsync(g_pf_d, w_host, wn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
            cudaSuccess ||
        cudaMemcpyAsync(g_pf_a, x_host, xn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
            cudaSuccess) {
        return -1;
    }
    dim3 grid((unsigned)((rows + SG_BM - 1) / SG_BM), (unsigned)((n + SG_BN - 1) / SG_BN));
    wg_sgemm_kernel<<<grid, 256, 0, g_stream>>>(g_pf_d, g_pf_a, g_pf_b, rows, cols, n);
    if (cudaMemcpyAsync(out_host, g_pf_b, on * sizeof(float), cudaMemcpyDeviceToHost, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    return (int)cudaStreamSynchronize(g_stream);
}

// GatedDeltaNet over n tokens. `zo` holds z on entry and the gated, normed
// output on return; `state` is updated in place. The conv history is the
// caller's to roll forward.
int wg_gdn_prefill(const float *mixed, const float *histb, const float *conv, float *zo,
                   const float *bb, const float *aa, const float *a_log, const float *dt_bias,
                   const float *norm, float *state, int n, int cd, int taps, int nkh, int nvh,
                   int dk, int dv, float eps) {
    if (n <= 0 || dk <= 0 || dv <= 0 || dv > 1024 || taps <= 0 || nvh <= 0 || nkh <= 0) {
        return -2;
    }
    if (wg_streams() != 0) return -1;
    int cw, ks, threads;
    size_t smem;
    if (const int rc = wg_gdn_scan_cfg(dk, dv, &cw, &ks, &threads, &smem)) return rc;
    const int hist = taps - 1;
    const int vd = nvh * dv;
    const size_t sz_mixed = (size_t)n * cd, sz_hist = (size_t)hist * cd;
    const size_t sz_conv = (size_t)cd * taps, sz_ba = (size_t)n * nvh;
    const size_t sz_state = (size_t)nvh * dk * dv, sz_o = (size_t)n * vd;
    const size_t total =
        sz_mixed + sz_hist + sz_conv + 2 * sz_ba + 2 * (size_t)nvh + dv + sz_state + 4;
    // a: inputs, b: zo, c: conv'd buffer, d: raw S^T q.
    if (PF_GROW(g_pf_a, g_pf_acap, total * sizeof(float)) ||
        PF_GROW(g_pf_b, g_pf_bcap, sz_o * sizeof(float)) ||
        PF_GROW(g_pf_c, g_pf_ccap, sz_mixed * sizeof(float)) ||
        PF_GROW(g_pf_d, g_pf_dcap, sz_o * sizeof(float))) {
        return -1;
    }
    float *d_mixed = g_pf_a, *d_hist = d_mixed + sz_mixed, *d_conv = d_hist + sz_hist;
    float *d_b = d_conv + sz_conv, *d_a = d_b + sz_ba, *d_alog = d_a + sz_ba;
    float *d_dtb = d_alog + nvh, *d_norm = d_dtb + nvh, *d_state = d_norm + dv;
    struct Up {
        float *d;
        const float *h;
        size_t n;
    };
    const Up ups[] = {
        {d_mixed, mixed, sz_mixed},    {d_hist, histb, sz_hist},     {d_conv, conv, sz_conv},
        {d_b, bb, sz_ba},              {d_a, aa, sz_ba},             {d_alog, a_log, (size_t)nvh},
        {d_dtb, dt_bias, (size_t)nvh}, {d_norm, norm, (size_t)dv},   {d_state, state, sz_state},
        {g_pf_b, zo, sz_o},
    };
    static int timing = -1;
    if (timing < 0) timing = getenv("WEAVER_GDN_TIMING") != NULL;
    cudaEvent_t ev[6];
    if (timing) {
        for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], g_stream);
    }
    for (const Up &u : ups) {
        if (u.n == 0) continue;
        if (cudaMemcpyAsync(u.d, u.h, u.n * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
            cudaSuccess) {
            return -1;
        }
    }
    if (timing) cudaEventRecord(ev[1], g_stream);
    wg_gdn_conv_k<<<(unsigned)((sz_mixed + 255) / 256), 256, 0, g_stream>>>(
        d_mixed, d_hist, d_conv, g_pf_c, n, cd, taps);
    const long nw = (long)n * nkh;
    wg_gdn_norm_k<<<(unsigned)((nw * 32 + 255) / 256), 256, 0, g_stream>>>(g_pf_c, n, cd, nkh, dk);
    const bool chunk = wg_gdn_chunk_ok(dk, dv, cd, nkh, nvh);
    if (chunk) {
        wg_gdn_gates_log_k<<<(unsigned)((sz_ba + 255) / 256), 256, 0, g_stream>>>(d_b, d_a, d_alog,
                                                                                  d_dtb, n, nvh);
    } else {
        wg_gdn_gates_k<<<(unsigned)((sz_ba + 255) / 256), 256, 0, g_stream>>>(d_b, d_a, d_alog,
                                                                              d_dtb, n, nvh);
    }
    if (timing) cudaEventRecord(ev[2], g_stream);
    if (chunk) {
        wg_gdn_chunk_run(g_pf_c, d_b, d_a, g_pf_d, d_state, n, cd, nkh, nvh, g_stream);
    } else {
        wg_gdn_scan<<<(unsigned)(nvh * (dv / cw)), (unsigned)threads, smem, g_stream>>>(
            g_pf_c, d_b, d_a, g_pf_d, d_state, n, cd, nkh, nvh, dk, dv, cw, ks);
    }
    if (timing) cudaEventRecord(ev[3], g_stream);
    const long no = (long)n * nvh;
    wg_gdn_out_k<<<(unsigned)((no * 32 + 255) / 256), 256, 0, g_stream>>>(g_pf_d, g_pf_b, d_norm,
                                                                         n, nvh, dv, eps, g_gdn_sig);
    if (cudaMemcpyAsync(zo, g_pf_b, sz_o * sizeof(float), cudaMemcpyDeviceToHost, g_stream) !=
            cudaSuccess ||
        cudaMemcpyAsync(state, d_state, sz_state * sizeof(float), cudaMemcpyDeviceToHost,
                        g_stream) != cudaSuccess) {
        return -1;
    }
    if (timing) {
        cudaEventRecord(ev[4], g_stream);
        cudaStreamSynchronize(g_stream);
        float a, b, c, d;
        cudaEventElapsedTime(&a, ev[0], ev[1]);
        cudaEventElapsedTime(&b, ev[1], ev[2]);
        cudaEventElapsedTime(&c, ev[2], ev[3]);
        cudaEventElapsedTime(&d, ev[3], ev[4]);
        fprintf(stderr, "GDNTIME n %d up %.2f pre %.2f scan %.2f post+down %.2f ms\n", n, a, b, c, d);
        for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
    }
    return (int)cudaStreamSynchronize(g_stream);
}

// Causal GQA attention for `n` query rows at positions qpos0.. against keys
// [0, qpos0 + n). `k`/`v` are the host cache, `[pos][nkv][hd]` at `kvtype`
// (0 f32, 1 f16, 2 bf16). `q` is `[n][nh*stride]` (rope'd, normed); `out` is
// `[n][nh*hd]`.
static int wg_attn_prefill_any(const float *q, int n, int qpos0, const void *k, const void *v,
                               const void *ks, const void *vs, int dev, int kvtype, int nh,
                               int nkv, int hd, int stride, float scale, int gated, float *out,
                               int qsub, int seg) {
    if (n <= 0 || nkv <= 0 || nh % nkv != 0 || stride < hd || qsub <= 0 || seg <= 0) return -2;
    if (gated && stride < 2 * hd) return -2;
    if (wg_streams() != 0) return -1;
    switch (hd) {
        case 64:
            return wg_fa_dispatch<64>(q, n, qpos0, k, v, ks, vs, dev, kvtype, nh, nkv, stride,
                                      scale, gated, out, qsub, seg);
        case 128:
            return wg_fa_dispatch<128>(q, n, qpos0, k, v, ks, vs, dev, kvtype, nh, nkv, stride,
                                       scale, gated, out, qsub, seg);
        case 256:
            return wg_fa_dispatch<256>(q, n, qpos0, k, v, ks, vs, dev, kvtype, nh, nkv, stride,
                                       scale, gated, out, qsub, seg);
    }
    return -2;
}

int wg_attn_prefill(const float *q, int n, int qpos0, const void *k, const void *v, int kvtype,
                    int nh, int nkv, int hd, int stride, float scale, int gated, float *out,
                    int qsub, int seg) {
    return wg_attn_prefill_any(q, n, qpos0, k, v, NULL, NULL, 0, kvtype, nh, nkv, hd, stride,
                               scale, gated, out, qsub, seg);
}

// The same over a layer's KV mirror (device addresses, any width, `ks`/`vs`
// the 8-bit scales or NULL), read in place: no KV crosses the bus. At 8 bits
// the keys are rotated and `q` must already be (`attn::rotate_q_i8`).
int wg_attn_prefill_mirror(const float *q, int n, int qpos0, const void *k, const void *v,
                           const void *ks, const void *vs, int kvtype, int nh, int nkv, int hd,
                           int stride, float scale, int gated, float *out, int qsub) {
    return wg_attn_prefill_any(q, n, qpos0, k, v, ks, vs, 1, kvtype, nh, nkv, hd, stride, scale,
                               gated, out, qsub, 1);
}

static void wg_rs_release(void);

// Give the prefill scratch back.
void wg_prefill_release(void) {
    wg_rs_release();
    if (g_pin) cudaFreeHost(g_pin);
    g_pin = NULL;
    g_pincap = 0;
    void **bufs[] = {(void **)&g_pf_a, (void **)&g_pf_b, (void **)&g_pf_c, (void **)&g_pf_d};
    size_t *caps[] = {&g_pf_acap, &g_pf_bcap, &g_pf_ccap, &g_pf_dcap};
    for (int i = 0; i < 4; ++i) {
        if (*bufs[i]) cudaFree(*bufs[i]);
        *bufs[i] = NULL;
        *caps[i] = 0;
    }
}

}  // extern "C"

// --- one routed expert, the whole MLP in one call -------------------------------
//
// Prefill hands an expert every row the router sent it (~80 rows per expert at a
// 2k-token batch on the 35B). Three separate GEMM calls cost three uploads,
// three downloads and three stream syncs per expert, and with ~200 experts a
// layer that round-tripping, not the arithmetic, was the stage: 11.4 s of a
// 2k-token prefill. Here the rows go up once, gate/up/SiLU/down run back to
// back on the card, and only the result comes home. The numerics are the
// three-call path's: each GEMM input is rounded to fp16 once after an exact
// power-of-two scale per row, products accumulate in f32, SiLU is in f32.

// The expert MLPs run between the attention and GDN stages, never alongside
// them, so they stage through the same four prefill buffers rather than
// asking a nearly full card for four more: a = rows x hidden in, b = gate | up,
// c = rows x hidden out, d = fp16 inputs. Only the per-row scales are their own.
static float *g_ex_x = NULL, *g_ex_g = NULL, *g_ex_u = NULL, *g_ex_y = NULL, *g_ex_s = NULL;
static __half *g_ex_xh = NULL;
static size_t g_ex_scap = 0;

static int wg_ex_bind(size_t xn, size_t gn, size_t big, size_t rows) {
    if (PF_GROW(g_pf_a, g_pf_acap, xn * sizeof(float)) ||
        PF_GROW(g_pf_b, g_pf_bcap, 2 * gn * sizeof(float)) ||
        PF_GROW(g_pf_c, g_pf_ccap, xn * sizeof(float)) ||
        PF_GROW(g_pf_d, g_pf_dcap, big * sizeof(__half)) ||
        PF_GROW(g_ex_s, g_ex_scap, rows * sizeof(float))) {
        return -1;
    }
    g_ex_x = g_pf_a;
    g_ex_g = g_pf_b;
    g_ex_u = g_pf_b + gn;
    g_ex_y = g_pf_c;
    g_ex_xh = (__half *)g_pf_d;
    return 0;
}

__global__ void wg_silu_mul(float *__restrict__ g, const float *__restrict__ u, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = g[i];
        g[i] = a / (1.0f + expf(-a)) * u[i];
    }
}

extern "C" {

int wg_expert_mlp_q4(const void *gq, const float *gs, const void *uq, const float *us,
                     const void *dq, const float *ds, int hidden, int inter, int log2group,
                     const float *x_host, int n, float *y_host) {
    const int group = 1 << log2group;
    if (n <= 0 || hidden <= 0 || inter <= 0 || (hidden & 31) || (inter & 31) || (group & 31)) {
        return -2;
    }
    if (wg_streams() != 0) return -1;
    const size_t xn = (size_t)n * hidden, gn = (size_t)n * inter;
    const size_t big = xn > gn ? xn : gn;
    if (wg_ex_bind(xn, gn, big, (size_t)n) != 0) return -1;
    if (cudaMemcpyAsync(g_ex_x, x_host, xn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    wg_x_prep(n, g_ex_x, g_ex_xh, g_ex_s, hidden);
    dim3 gi((unsigned)((inter + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_q4_gemm_launch(gq, gs, g_ex_xh, g_ex_s, g_ex_g, NULL, inter,
                                               hidden, n, (hidden + group - 1) / group, log2group);
    wg_q4_gemm_launch(uq, us, g_ex_xh, g_ex_s, g_ex_u, NULL, inter,
                                               hidden, n, (hidden + group - 1) / group, log2group);
    wg_silu_mul<<<(unsigned)((gn + 255) / 256), 256, 0, g_stream>>>(g_ex_g, g_ex_u, (long)gn);
    wg_x_prep(n, g_ex_g, g_ex_xh, g_ex_s, inter);
    dim3 gd((unsigned)((hidden + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_q4_gemm_launch(dq, ds, g_ex_xh, g_ex_s, g_ex_y, NULL, hidden,
                                               inter, n, (inter + group - 1) / group, log2group);
    if (cudaMemcpyAsync(y_host, g_ex_y, xn * sizeof(float), cudaMemcpyDeviceToHost, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    return (int)cudaStreamSynchronize(g_stream);
}

void wg_expert_release(void) {
    // a..d belong to wg_prefill_release; only the aliases and the scales here.
    if (g_ex_s) cudaFree(g_ex_s);
    g_ex_s = NULL;
    g_ex_scap = 0;
    g_ex_x = g_ex_g = g_ex_u = g_ex_y = NULL;
    g_ex_xh = NULL;
}

}  // extern "C"

// --- many routed experts, one launch per projection -----------------------------
//
// One expert per call left the card idle: an expert's ~80-130 prefill rows
// make a 16-block grid for its gate GEMM on a 24-SM card, and each block walks
// 64 K-stages back to back, so a 0.8 GFLOP expert took ~1.5 ms. Here every
// expert whose blob has landed goes in one launch per projection, with the grid
// spanning (row tiles, token tiles, experts): the experts' rows are
// concatenated, a table gives each expert its weight pointers, row offset and
// row count, and blocks past an expert's rows exit. Same numerics as the
// single-expert path (fp16 inputs after an exact per-row power-of-two scale,
// f32 accumulation, f32 SiLU).

struct WgExpertRef {
    unsigned long long gq, gs, uq, us, dq, ds;
    int off, n;
};

template <int WHICH>  // 0 gate, 1 up, 2 down
__global__ __launch_bounds__(128) void wg_gemm_tc_grouped(const WgExpertRef *__restrict__ tab,
                                                          const __half *__restrict__ xh,
                                                          const float *__restrict__ xs,
                                                          float *__restrict__ out, int rows,
                                                          int cols, int ngroups, int log2group) {
    __shared__ __align__(16) __half Ws[GM_BM * GM_LD];
    __shared__ __align__(16) __half Xs[GM_BN * GM_LD];
    __shared__ float Ss[GM_BM];
    const WgExpertRef ref = tab[blockIdx.z];
    const int n = ref.n;
    const int n0 = blockIdx.y * GM_BN;
    if (n0 >= n) return;
    const void *wv = (const void *)(WHICH == 0 ? ref.gq : WHICH == 1 ? ref.uq : ref.dq);
    const float *scales = (const float *)(WHICH == 0 ? ref.gs : WHICH == 1 ? ref.us : ref.ds);
    const __half *xb = xh + (long)ref.off * cols;
    const float *xsb = xs + ref.off;
    float *ob = out + (long)ref.off * rows;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int m0 = blockIdx.x * GM_BM;
    const int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += GM_BK) {
        if (tid < GM_BM) {
            const int r = m0 + tid;
            uint4 v = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            float s = 0.0f;
            if (r < rows) {
                v = ((const uint4 *)wv)[(long)r * (cols >> 5) + (k0 >> 5)];
                s = scales[(long)r * ngroups + (k0 >> log2group)];
            }
            uint4 *dst = (uint4 *)(Ws + tid * GM_LD);
            const unsigned int wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                dst[q] = make_uint4(wg_nib2(wd[q], 0), wg_nib2(wd[q], 1), wg_nib2(wd[q], 2),
                                    wg_nib2(wd[q], 3));
            }
            Ss[tid] = s;
        }
        for (int i = tid; i < GM_BN * 4; i += 128) {
            const int tt = i >> 2, c8 = (i & 3) * 8, t = n0 + tt;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < n) v = *(const uint4 *)(xb + (long)t * cols + k0 + c8);
            *(uint4 *)(Xs + tt * GM_LD + c8) = v;
        }
        __syncthreads();

        float part[2][4][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) part[i][j][k] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const __half *p = Ws + (wm + mi * 16 + g) * GM_LD + kk + 2 * tig;
                a[mi][0] = *(const uint32_t *)p;
                a[mi][1] = *(const uint32_t *)(p + 8 * GM_LD);
                a[mi][2] = *(const uint32_t *)(p + 8);
                a[mi][3] = *(const uint32_t *)(p + 8 * GM_LD + 8);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const __half *p = Xs + (wn + ni * 8 + g) * GM_LD + kk + 2 * tig;
                b[ni][0] = *(const uint32_t *)p;
                b[ni][1] = *(const uint32_t *)(p + 8);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) wg_mma16816(part[mi][ni], a[mi], b[ni]);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float s0 = Ss[wm + mi * 16 + g], s1 = Ss[wm + mi * 16 + g + 8];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] += part[mi][ni][0] * s0;
                acc[mi][ni][1] += part[mi][ni][1] * s0;
                acc[mi][ni][2] += part[mi][ni][2] * s1;
                acc[mi][ni][3] += part[mi][ni][3] * s1;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = m0 + wm + mi * 16 + g + (e >> 1) * 8;
                const int t = n0 + wn + ni * 8 + 2 * tig + (e & 1);
                if (r < rows && t < n) ob[(long)t * rows + r] = acc[mi][ni][e] * xsb[t];
            }
        }
    }
}

// The second form for a group of experts (`g2_tile`, bit-identical to the first):
// block z is expert z, its rows `ref.off ..` of the staged tokens.
template <int WHICH>
__global__ __launch_bounds__(256) void wg_gemm_q4v2_grouped(const WgExpertRef *__restrict__ tab,
                                                            const __half *__restrict__ xh,
                                                            const float *__restrict__ xs,
                                                            float *__restrict__ out, int rows,
                                                            int cols, int ngroups, int log2group) {
    const WgExpertRef ref = tab[blockIdx.z];
    const int n0 = blockIdx.y * G2_BN;
    if (n0 >= ref.n) return;
    const void *wv = (const void *)(WHICH == 0 ? ref.gq : WHICH == 1 ? ref.uq : ref.dq);
    const float *scales = (const float *)(WHICH == 0 ? ref.gs : WHICH == 1 ? ref.us : ref.ds);
    g2_tile(wv, scales, xh + (long)ref.off * cols, xs + ref.off, out + (long)ref.off * rows, NULL,
            rows, cols, ref.n, ngroups, log2group, blockIdx.x * G2_BM, n0);
}

// The third forms for a group of experts (see `g3_tile_f16` / `g3_tile_i8`).
template <int WHICH>
__global__ __launch_bounds__(256) void wg_gemm_q4v3_f16_grouped(const WgExpertRef *__restrict__ tab,
                                                                const __half *__restrict__ xh,
                                                                const float *__restrict__ xs,
                                                                float *__restrict__ out, int rows,
                                                                int cols, int ngroups, int log2group) {
    const WgExpertRef ref = tab[blockIdx.z];
    const int n0 = blockIdx.y * G2_BN;
    if (n0 >= ref.n) return;
    const void *wv = (const void *)(WHICH == 0 ? ref.gq : WHICH == 1 ? ref.uq : ref.dq);
    const float *scales = (const float *)(WHICH == 0 ? ref.gs : WHICH == 1 ? ref.us : ref.ds);
    g3_tile_f16(wv, scales, xh + (long)ref.off * cols, xs + ref.off, out + (long)ref.off * rows, NULL,
                rows, cols, ref.n, ngroups, log2group, blockIdx.x * G2_BM, n0);
}
template <int WHICH>
__global__ __launch_bounds__(256) void wg_gemm_q4v3_i8_grouped(const WgExpertRef *__restrict__ tab,
                                                               const signed char *__restrict__ xq,
                                                               const float *__restrict__ xa,
                                                               const float *__restrict__ xs,
                                                               float *__restrict__ out, int rows,
                                                               int cols, int ngroups, int log2group) {
    const WgExpertRef ref = tab[blockIdx.z];
    const int n0 = blockIdx.y * G2_BN;
    if (n0 >= ref.n) return;
    const void *wv = (const void *)(WHICH == 0 ? ref.gq : WHICH == 1 ? ref.uq : ref.dq);
    const float *scales = (const float *)(WHICH == 0 ? ref.gs : WHICH == 1 ? ref.us : ref.ds);
    g3_tile_i8(wv, scales, xq + (long)ref.off * cols, xa + (long)ref.off * (cols >> 5), xs + ref.off,
               out + (long)ref.off * rows, NULL, rows, cols, ref.n, ngroups, log2group,
               blockIdx.x * G2_BM, n0);
}

// Every grouped launch goes through here: `tiles` token tiles of 64, `ne` experts.
static_assert(GM_BN == G2_BN, "grouped launches count token tiles of GM_BN for both forms");
template <int WHICH>
static void wg_q4_grouped_launch(unsigned tiles, int ne, const WgExpertRef *tab, const __half *xh,
                                 const float *xs, float *out, int rows, int cols, int ngroups,
                                 int log2group) {
    if (wg_gemm_v2_on() && (cols % G2_BK) == 0) {
        dim3 grid((unsigned)((rows + G2_BM - 1) / G2_BM), tiles, (unsigned)ne);
        const int mode = wg_gemm_mode();
        if (mode == 1) {
            wg_gemm_q4v3_f16_grouped<WHICH><<<grid, 256, 0, g_stream>>>(tab, xh, xs, out, rows, cols,
                                                                        ngroups, log2group);
            return;
        }
        if (mode == 2) {
            const WgXSide *sd = wg_xside_find(xh);
            if (sd && sd->cap > 0) {
                wg_gemm_q4v3_i8_grouped<WHICH><<<grid, 256, 0, g_stream>>>(
                    tab, sd->q, sd->a, xs, out, rows, cols, ngroups, log2group);
                return;
            }
        }
        wg_gemm_q4v2_grouped<WHICH><<<grid, 256, 0, g_stream>>>(tab, xh, xs, out, rows, cols,
                                                                ngroups, log2group);
    } else {
        dim3 grid((unsigned)((rows + GM_BM - 1) / GM_BM), tiles, (unsigned)ne);
        wg_gemm_tc_grouped<WHICH><<<grid, 128, 0, g_stream>>>(tab, xh, xs, out, rows, cols,
                                                              ngroups, log2group);
    }
}

static WgExpertRef *g_ex_tab = NULL;
static size_t g_ex_tabcap = 0;

extern "C" {

// `ptrs` holds six device addresses per expert (gate q/s, up q/s, down q/s),
// `counts` each expert's row count; the rows of `x`/`y` are the experts' rows
// concatenated in that order.
int wg_experts_mlp_q4(const unsigned long long *ptrs, const int *counts, int ne, int hidden,
                      int inter, int log2group, const float *x_host, float *y_host) {
    const int group = 1 << log2group;
    if (ne <= 0 || hidden <= 0 || inter <= 0 || (hidden & 31) || (inter & 31) || (group & 31)) {
        return -2;
    }
    if (wg_streams() != 0) return -1;
    WgExpertRef tab_h[1024];
    if (ne > 1024) return -2;
    int rows = 0, maxn = 0;
    for (int e = 0; e < ne; ++e) {
        const unsigned long long *p = ptrs + 6 * e;
        tab_h[e] = WgExpertRef{p[0], p[1], p[2], p[3], p[4], p[5], rows, counts[e]};
        rows += counts[e];
        if (counts[e] > maxn) maxn = counts[e];
    }
    if (rows <= 0) return 0;
    const size_t xn = (size_t)rows * hidden, gn = (size_t)rows * inter;
    const size_t big = xn > gn ? xn : gn;
    if (wg_ex_bind(xn, gn, big, (size_t)rows) != 0 ||
        PF_GROW(g_ex_tab, g_ex_tabcap, (size_t)ne * sizeof(WgExpertRef))) {
        return -1;
    }
    if (cudaMemcpyAsync(g_ex_tab, tab_h, (size_t)ne * sizeof(WgExpertRef), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess ||
        cudaMemcpyAsync(g_ex_x, x_host, xn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
            cudaSuccess) {
        return -1;
    }
    const unsigned tiles = (unsigned)((maxn + GM_BN - 1) / GM_BN);
    wg_x_prep(rows, g_ex_x, g_ex_xh, g_ex_s, hidden);
    dim3 gi((unsigned)((inter + GM_BM - 1) / GM_BM), tiles, (unsigned)ne);
    const int ng_h = (hidden + group - 1) / group, ng_i = (inter + group - 1) / group;
    wg_q4_grouped_launch<0>(tiles, ne, g_ex_tab, g_ex_xh, g_ex_s, g_ex_g, inter,
                                                    hidden, ng_h, log2group);
    wg_q4_grouped_launch<1>(tiles, ne, g_ex_tab, g_ex_xh, g_ex_s, g_ex_u, inter,
                                                    hidden, ng_h, log2group);
    wg_silu_mul<<<(unsigned)((gn + 255) / 256), 256, 0, g_stream>>>(g_ex_g, g_ex_u, (long)gn);
    wg_x_prep(rows, g_ex_g, g_ex_xh, g_ex_s, inter);
    dim3 gd((unsigned)((hidden + GM_BM - 1) / GM_BM), tiles, (unsigned)ne);
    wg_q4_grouped_launch<2>(tiles, ne, g_ex_tab, g_ex_xh, g_ex_s, g_ex_y, hidden,
                                                    inter, ng_i, log2group);
    if (cudaMemcpyAsync(y_host, g_ex_y, xn * sizeof(float), cudaMemcpyDeviceToHost, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    return (int)cudaStreamSynchronize(g_stream);
}

void wg_experts_release(void) {
    if (g_ex_tab) cudaFree(g_ex_tab);
    g_ex_tab = NULL;
    g_ex_tabcap = 0;
}

}  // extern "C"

extern "C" {

// Page-lock a host buffer the caller owns for the life of the process (the
// pager's per-reader staging buffers), so a copy out of it is a straight DMA
// instead of a bounce through the driver's own pinned staging.
int wg_host_register(void *p, size_t bytes) {
    if (p == NULL || bytes == 0) return -2;
    const cudaError_t rc = cudaHostRegister(p, bytes, cudaHostRegisterDefault);
    if (rc != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return 0;
}

void wg_host_unregister(void *p) {
    if (p != NULL && cudaHostUnregister(p) != cudaSuccess) cudaGetLastError();
}

}  // extern "C"

// --- the MoE layer's rows stay on the card ---------------------------------------
//
// Gathering an expert's rows on the host and shipping them over moved every
// token across PCIe once per expert it was routed to (top-k = 8 times), both
// ways, plus a host gather and scatter of the same volume: at a 2k-token chunk
// on the 35B that was 2.5 s of host copies and most of 3.6 s of "device" time.
// Here the layer's n rows go up once, each group gathers its routed rows by
// index on the card, and the weighted expert outputs are added into an n-row
// accumulator that comes home once. The sum is over the same terms as the host
// scatter, and each token's rows are added in a fixed order within a group
// (`wg_segment_add`, no atomics), so the order of the additions is the order
// the pager hands experts out: as they land by default, which varies from run
// to run in the last bits, or in request order with `WEAVER_DETERMINISTIC=1`,
// which gives the same bits on every run. The paths agree to f32 rounding.

static float *g_mx = NULL, *g_mo = NULL;
static size_t g_mxcap = 0, g_mocap = 0;
static int *g_ex_idx = NULL;
static size_t g_ex_idxcap = 0;
// The group's rows ordered by token (`[rows]` row order, `[nu+1]` starts, `[nu]`
// tokens), so each token's additions happen in one thread in a fixed order.
static int *g_ex_seg = NULL;
static size_t g_ex_segcap = 0;
static float *g_ex_w = NULL;
static size_t g_ex_wcap = 0;
static int g_moe_n = 0, g_moe_hidden = 0;
// What the groups gather from: the staged copy, or rows already on the card.
static const float *g_mx_src = NULL;

__global__ void wg_gather_rows(const float *__restrict__ mx, const int *__restrict__ idx,
                               float *__restrict__ dst, long total, int hidden) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long r = i / hidden;
    const int d = (int)(i % hidden);
    dst[i] = mx[(long)idx[r] * hidden + d];
}

// The deterministic form of `wg_scatter_add`: one thread per (token, column)
// adds that token's rows in the group's order. Float addition depends on its
// order, and the atomics' order is the scheduler's, so two runs of the same
// prompt used to disagree in the last bits of every expert sum.
__global__ void wg_segment_add(const float *__restrict__ y, const float *__restrict__ w,
                               const int *__restrict__ seg, int rows, int nu,
                               float *__restrict__ mo, int hidden) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)nu * hidden) return;
    const int u = (int)(i / hidden), d = (int)(i % hidden);
    const int *ord = seg, *start = seg + rows, *tok = seg + rows + nu + 1;
    float *o = &mo[(long)tok[u] * hidden + d];
    float acc = *o;
    for (int j = start[u]; j < start[u + 1]; ++j) {
        const int r = ord[j];
        acc += w[r] * y[(long)r * hidden + d];
    }
    *o = acc;
}

extern "C" {

// Stage a MoE layer's input rows and zero its accumulator.
int wg_moe_begin(const float *x_host, int n, int hidden) {
    if (n <= 0 || hidden <= 0) return -2;
    if (wg_streams() != 0) return -1;
    const size_t xn = (size_t)n * hidden;
    if (PF_GROW(g_mx, g_mxcap, xn * sizeof(float)) || PF_GROW(g_mo, g_mocap, xn * sizeof(float))) {
        return -1;
    }
    if (wg_h2d_pin(g_mx, x_host, xn * sizeof(float)) != 0 ||
        cudaMemsetAsync(g_mo, 0, xn * sizeof(float), g_stream) != cudaSuccess) {
        return -1;
    }
    g_mx_src = g_mx;
    g_moe_n = n;
    g_moe_hidden = hidden;
    return 0;
}

// The same with the layer's rows already on the card (the residual stream's
// normed rows): nothing is uploaded, the groups gather from `x_dev`.
int wg_moe_begin_dev(const float *x_dev, int n, int hidden) {
    if (n <= 0 || hidden <= 0 || !x_dev) return -2;
    if (wg_streams() != 0) return -1;
    const size_t xn = (size_t)n * hidden;
    if (PF_GROW(g_mo, g_mocap, xn * sizeof(float))) return -1;
    if (cudaMemsetAsync(g_mo, 0, xn * sizeof(float), g_stream) != cudaSuccess) return -1;
    g_mx_src = x_dev;
    g_moe_n = n;
    g_moe_hidden = hidden;
    return 0;
}

// Drop the layer's device accumulation: some expert launch was refused, the
// sums never reached the residual, and the caller reruns the layer's MoE.
void wg_moe_abandon(void) {
    g_moe_n = 0;
}

// The layer's accumulated expert outputs, added into the device residual.
int wg_moe_end_dev(float *r_dev) {
    if (g_moe_n <= 0 || !r_dev) return -2;
    const size_t xn = (size_t)g_moe_n * g_moe_hidden;
    g_moe_n = 0;
    if (wg_add_dev(r_dev, g_mo, xn) != 0) return -1;
    return (int)cudaStreamSynchronize(g_stream);
}

// A group of experts against the staged rows: `rowidx[r]` is the token of the
// group's r-th routed row (experts' rows concatenated, `counts` each), `w[r]`
// its router weight. Results are added into the accumulator; nothing comes home.
int wg_experts_mlp_q4_acc(const unsigned long long *ptrs, const int *counts, int ne, int hidden,
                          int inter, int log2group, const int *rowidx, const float *w) {
    const int group = 1 << log2group;
    if (ne <= 0 || ne > 1024 || hidden != g_moe_hidden || g_moe_n <= 0 || inter <= 0 ||
        (hidden & 31) || (inter & 31) || (group & 31)) {
        return -2;
    }
    if (wg_streams() != 0) return -1;
    WgExpertRef tab_h[1024];
    int rows = 0, maxn = 0;
    for (int e = 0; e < ne; ++e) {
        const unsigned long long *p = ptrs + 6 * e;
        tab_h[e] = WgExpertRef{p[0], p[1], p[2], p[3], p[4], p[5], rows, counts[e]};
        rows += counts[e];
        if (counts[e] > maxn) maxn = counts[e];
    }
    if (rows <= 0) return 0;
    const size_t xn = (size_t)rows * hidden, gn = (size_t)rows * inter;
    const size_t big = xn > gn ? xn : gn;
    if (wg_ex_bind(xn, gn, big, (size_t)rows) != 0 ||
        PF_GROW(g_ex_tab, g_ex_tabcap, (size_t)ne * sizeof(WgExpertRef)) ||
        PF_GROW(g_ex_idx, g_ex_idxcap, (size_t)rows * sizeof(int)) ||
        PF_GROW(g_ex_w, g_ex_wcap, (size_t)rows * sizeof(float))) {
        return -1;
    }
    if (cudaMemcpyAsync(g_ex_tab, tab_h, (size_t)ne * sizeof(WgExpertRef), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess ||
        cudaMemcpyAsync(g_ex_idx, rowidx, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess ||
        cudaMemcpyAsync(g_ex_w, w, (size_t)rows * sizeof(float), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess) {
        return -1;
    }
    wg_gather_rows<<<(unsigned)((xn + 255) / 256), 256, 0, g_stream>>>(g_mx_src, g_ex_idx, g_ex_x,
                                                                       (long)xn, hidden);
    const unsigned tiles = (unsigned)((maxn + GM_BN - 1) / GM_BN);
    wg_x_prep(rows, g_ex_x, g_ex_xh, g_ex_s, hidden);
    dim3 gi((unsigned)((inter + GM_BM - 1) / GM_BM), tiles, (unsigned)ne);
    const int ng_h = (hidden + group - 1) / group, ng_i = (inter + group - 1) / group;
    wg_q4_grouped_launch<0>(tiles, ne, g_ex_tab, g_ex_xh, g_ex_s, g_ex_g, inter,
                                                    hidden, ng_h, log2group);
    wg_q4_grouped_launch<1>(tiles, ne, g_ex_tab, g_ex_xh, g_ex_s, g_ex_u, inter,
                                                    hidden, ng_h, log2group);
    wg_silu_mul<<<(unsigned)((gn + 255) / 256), 256, 0, g_stream>>>(g_ex_g, g_ex_u, (long)gn);
    wg_x_prep(rows, g_ex_g, g_ex_xh, g_ex_s, inter);
    dim3 gd((unsigned)((hidden + GM_BM - 1) / GM_BM), tiles, (unsigned)ne);
    wg_q4_grouped_launch<2>(tiles, ne, g_ex_tab, g_ex_xh, g_ex_s, g_ex_y, hidden,
                                                    inter, ng_i, log2group);
    // Each token's rows in the group's order (a stable counting sort on the
    // host, which has the token of every row), then one ordered add per token.
    static int *seg_h = NULL;
    static size_t seg_hcap = 0;
    const size_t need = (size_t)3 * rows + 1 + (size_t)g_moe_n;
    if (need > seg_hcap) {
        free(seg_h);
        seg_h = (int *)malloc(need * sizeof(int));
        seg_hcap = seg_h ? need : 0;
        if (!seg_h) return -1;
    }
    int *cnt = seg_h + 3 * rows + 1;  // [g_moe_n] per-token counts, scratch
    memset(cnt, 0, (size_t)g_moe_n * sizeof(int));
    for (int r = 0; r < rows; ++r) {
        if (rowidx[r] < 0 || rowidx[r] >= g_moe_n) return -2;
        cnt[rowidx[r]]++;
    }
    int nu = 0;
    for (int t = 0; t < g_moe_n; ++t) nu += cnt[t] > 0;
    int *ord = seg_h, *start = seg_h + rows, *tok = seg_h + rows + nu + 1;
    // Starts in token order; `cnt` becomes each token's write cursor.
    int u = 0, at = 0;
    for (int t = 0; t < g_moe_n; ++t) {
        if (!cnt[t]) continue;
        start[u] = at;
        tok[u] = t;
        const int c = cnt[t];
        cnt[t] = at;
        at += c;
        ++u;
    }
    start[nu] = at;
    for (int r = 0; r < rows; ++r) ord[cnt[rowidx[r]]++] = r;
    const size_t segn = (size_t)rows + 2 * (size_t)nu + 1;
    if (PF_GROW(g_ex_seg, g_ex_segcap, segn * sizeof(int)) ||
        cudaMemcpyAsync(g_ex_seg, seg_h, segn * sizeof(int), cudaMemcpyHostToDevice, g_stream) !=
            cudaSuccess) {
        return -1;
    }
    const size_t un = (size_t)nu * hidden;
    wg_segment_add<<<(unsigned)((un + 255) / 256), 256, 0, g_stream>>>(g_ex_y, g_ex_w, g_ex_seg,
                                                                       rows, nu, g_mo, hidden);
    // The host's index and weight arrays are pageable and may be freed when this
    // returns, and the next group reuses the device buffers: finish here.
    return (int)cudaStreamSynchronize(g_stream);
}

// The layer's accumulated expert outputs, `[n][hidden]`.
// The layer's accumulated expert outputs, added into `out_host` (`[n][hidden]`).
int wg_moe_end(float *out_host) {
    if (g_moe_n <= 0) return -2;
    const size_t xn = (size_t)g_moe_n * g_moe_hidden;
    g_moe_n = 0;
    return wg_d2h_pin(out_host, g_mo, xn * sizeof(float), 1);
}

void wg_moe_release(void) {
    float **f[] = {&g_mx, &g_mo, &g_ex_w};
    size_t *fc[] = {&g_mxcap, &g_mocap, &g_ex_wcap};
    for (int i = 0; i < 3; ++i) {
        if (*f[i]) cudaFree(*f[i]);
        *f[i] = NULL;
        *fc[i] = 0;
    }
    if (g_ex_idx) cudaFree(g_ex_idx);
    g_ex_idx = NULL;
    g_ex_idxcap = 0;
    if (g_ex_seg) cudaFree(g_ex_seg);
    g_ex_seg = NULL;
    g_ex_segcap = 0;
    g_moe_n = 0;
}

}  // extern "C"

extern "C" {

// Copy `bytes` of host data into prefill scratch `which` (0 = c, 1 = d) and
// return its device address, or NULL. For K/V rows on their way into the KV
// mirror; the mirror-reading attention does not use c/d, so they are free.
void *wg_pf_stage(const void *host, size_t bytes, int which) {
    if (wg_streams() != 0 || bytes == 0) return NULL;
    float **buf = which ? &g_pf_d : &g_pf_c;
    size_t *cap = which ? &g_pf_dcap : &g_pf_ccap;
    if (wg_pf_grow((void **)buf, cap, bytes) != 0) return NULL;
    if (cudaMemcpyAsync(*buf, host, bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaStreamSynchronize(g_stream) != cudaSuccess) {
        return NULL;
    }
    return *buf;
}

}  // extern "C"

// --- device-resident decode, round 2: fewer, wider launches ---------------------
//
// Measured on the 35B (CUDA events, ms/token): the routed experts were 8.4 ms as
// 4 launches each (~23 us apiece, launch- and latency-bound), the GatedDeltaNet
// recurrence 2.1 ms as one block per head (32 blocks on 24 SMs, each thread
// walking 128 dependent rows), and the in-projections 2.9 ms as four launches of
// which two are 32-row bf16 GEMVs that leave the card nearly idle. These kernels
// replace those shapes; the arithmetic is the same, the grouping is not.


// --- grouped four-rows-per-warp GEMV ----------------------------------------------
//
// The grouped launches above first reused `wg_gemv_q4_grouped`, which is one row
// per warp with a scale load per word: measured on the 35B it made the fused
// GatedDeltaNet in-projections *slower* than the separate rows4 launches they
// replaced (2.9 -> 4.7 ms/token). This is `wg_gemv_q4_rows4`'s inner loop with
// `blockIdx.y` choosing the matrix, its input (`xs + e*xstride`, 0 for a shared
// input) and its output slice.
__global__ __launch_bounds__(256) void wg_gemv_q4_rows4_g(
    const unsigned long long *__restrict__ qb, const unsigned long long *__restrict__ sb,
    const float *__restrict__ xs, long xstride, float *__restrict__ outs, int rows, int cols,
    int ngroups, int log2group) {
    const int e = blockIdx.y;
    const uint4 *w = (const uint4 *)qb[e];
    const float *scales = (const float *)sb[e];
    const float4 *x = (const float4 *)(xs + (long)e * xstride);
    float *out = outs + (long)e * rows;
    const int lane = threadIdx.x & (WG_WARP - 1);
    const int wid = threadIdx.x / WG_WARP;
    const int cols32 = cols >> 5;
    const int stride = gridDim.x * WG_WARPS * WG_ROWS_PER_WARP;
    for (int r = (blockIdx.x * WG_WARPS + wid) * WG_ROWS_PER_WARP; r < rows; r += stride) {
        const uint4 *w0 = w + (long)r * cols32;
        const uint4 *w1 = w0 + cols32;
        const uint4 *w2 = w1 + cols32;
        const uint4 *w3 = w2 + cols32;
        const float *s0 = scales + (long)r * ngroups;
        const float *s1 = s0 + ngroups;
        const float *s2 = s1 + ngroups;
        const float *s3 = s2 + ngroups;
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int i = lane; i < cols32; i += WG_WARP) {
            const int g = (i << 5) >> log2group;
            const float4 *xr = x + (i << 3);
            const uint4 v0 = w0[i], v1 = w1[i], v2 = w2[i], v3 = w3[i];
            const float p0 = s0[g], p1 = s1[g], p2 = s2[g], p3 = s3[g];
            wg_acc32(v0, xr, p0, a0);
            wg_acc32(v1, xr, p1, a1);
            wg_acc32(v2, xr, p2, a2);
            wg_acc32(v3, xr, p3, a3);
        }
        const float t0 = wg_warp_reduce((a0.x + a0.y) + (a0.z + a0.w));
        const float t1 = wg_warp_reduce((a1.x + a1.y) + (a1.z + a1.w));
        const float t2 = wg_warp_reduce((a2.x + a2.y) + (a2.z + a2.w));
        const float t3 = wg_warp_reduce((a3.x + a3.y) + (a3.z + a3.w));
        if (lane == 0) {
            out[r] = t0;
            out[r + 1] = t1;
            out[r + 2] = t2;
            out[r + 3] = t3;
        }
    }
}

// Used by the grouped entry points when the row count is a multiple of four.
static int wg_rows4_g(const unsigned long long *qb, const unsigned long long *sb, int n, int rows,
                      int cols, int log2group, const float *xs, long xstride, float *out) {
    const int group = 1 << log2group;
    dim3 grid((unsigned)wg_grid_rows4(rows), (unsigned)n);
    wg_gemv_q4_rows4_g<<<grid, 256, 0, g_stream>>>(qb, sb, xs, xstride, out, rows, cols,
                                                  (cols + group - 1) / group, log2group);
    return 0;
}

// A layer's resident experts in one grid: `qb`/`sb` are device arrays of
// per-matrix base addresses (`blockIdx.y` picks the matrix), `x` is shared.
// Same inner loop as `wg_gemv_q4_grouped`, which this launches.
extern "C" int wg_d_q4_grouped(const unsigned long long *qb, const unsigned long long *sb, int n,
                               int rows, int cols, int log2group, const float *x, float *out) {
    const int group = 1 << log2group;
    if (n <= 0 || n > 65535 || rows <= 0 || (cols & 31) != 0 || (group & 31) != 0) return -2;
    if ((rows & (WG_ROWS_PER_WARP - 1)) == 0) return wg_rows4_g(qb, sb, n, rows, cols, log2group, x, 0, out);
    dim3 grid((unsigned)wg_grid(rows), (unsigned)n);
    wg_gemv_q4_grouped<<<grid, 256, 0, g_stream>>>(qb, sb, (const float4 *)x, out, rows, cols,
                                                  (cols + group - 1) / group, log2group);
    return 0;
}

// The same, each matrix with its own input row (`xs + e*cols`): the down
// projections, each expert reading its own hidden activation.
extern "C" int wg_d_q4_grouped_x(const unsigned long long *qb, const unsigned long long *sb, int n,
                                 int rows, int cols, int log2group, const float *xs, float *out) {
    const int group = 1 << log2group;
    if (n <= 0 || n > 65535 || rows <= 0 || (cols & 31) != 0 || (group & 31) != 0) return -2;
    if ((rows & (WG_ROWS_PER_WARP - 1)) == 0) {
        return wg_rows4_g(qb, sb, n, rows, cols, log2group, xs, (long)cols, out);
    }
    dim3 grid((unsigned)wg_grid(rows), (unsigned)n);
    wg_gemv_q4_grouped_x<<<grid, 256, 0, g_stream>>>(qb, sb, xs, out, rows, cols,
                                                    (cols + group - 1) / group, log2group);
    return 0;
}

// `gu` is `[2n][inter]`: gate of expert e at row 2e, up at 2e+1.
__global__ void wg_d_silu_mul_pairs_kernel(const float *gu, float *h, int n, int inter) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * inter) return;
    const int e = i / inter, t = i - e * inter;
    const float g = gu[(size_t)(2 * e) * inter + t];
    h[i] = wg_silu(g) * gu[(size_t)(2 * e + 1) * inter + t];
}

extern "C" int wg_d_silu_mul_pairs(const float *gu, float *h, int n, int inter) {
    const int total = n * inter;
    wg_d_silu_mul_pairs_kernel<<<(total + 255) / 256, 256, 0, g_stream>>>(gu, h, n, inter);
    return 0;
}

// x += sum_e w[e] * ys[e]. With `c_last`, the last weight is sigmoid(c_last[0])
// instead of w[n-1]: the shared expert's gate, computed on the card.
__global__ void wg_d_wsum_kernel(float *x, const float *ys, const float *w, int n, int hidden,
                                 const float *c_last) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= hidden) return;
    float acc = 0.0f;
    for (int e = 0; e < n; ++e) {
        float we = w[e];
        if (c_last && e == n - 1) we = 1.0f / (1.0f + expf(-c_last[0]));
        acc += we * ys[(size_t)e * hidden + t];
    }
    x[t] += acc;
}

extern "C" int wg_d_wsum(float *x, const float *ys, const float *w, int n, int hidden,
                         const float *c_last) {
    wg_d_wsum_kernel<<<(hidden + 255) / 256, 256, 0, g_stream>>>(x, ys, w, n, hidden, c_last);
    return 0;
}

// ---------------------------------------------------------------------------
// A second card ("the peer") as an expert tier that computes in place.
//
// The peer holds experts card 0 has no room for, and runs them where they are:
// a token's normed row (hidden floats) goes over, the weighted sum of those
// experts comes back, ~8 KB each way per layer instead of 1.6 MB per expert.
// Its work is queued on its own stream before card 0 computes its own experts,
// so the two cards run at once; `wg_peer_join` makes card 0's stream wait for
// the peer's sum and adds it in.
//
// The peer runs the same `wg_d_*` steps as card 0. They launch on `g_stream`,
// so while queuing peer work `g_stream` is pointed at the peer's stream (this
// is single-threaded: only the decode thread calls these). The peer may be
// card 0 itself (`WEAVER_PEER_DEVICE=<own card>`): a separate stream and
// arena on one card, which exercises every copy and wait without a second
// GPU.
// ---------------------------------------------------------------------------
static int g_peer = -1;
static cudaStream_t g_ps = NULL;       // on the peer
static cudaEvent_t g_pev_done = NULL;  // on the peer: its sum has landed on card 0
static cudaEvent_t g_pev_x = NULL;     // on card 0: the row is ready to send
static cudaEvent_t g_pev_tab = NULL;   // on the peer: the last tables have been copied
static unsigned long long *g_ptab_host = NULL;  // pinned: the copies are asynchronous
static float *g_pw_host = NULL;
static int g_ptab_host_m = 0;
static float *g_px = NULL, *g_pgu = NULL, *g_ph = NULL, *g_pys = NULL, *g_py = NULL, *g_pw = NULL;
static unsigned long long *g_ptab = NULL;
static int g_pcap_m = 0, g_pcap_hidden = 0, g_pcap_inter = 0;
static float *g_py0 = NULL;  // on card 0: the peer's sum
static int g_py0_cap = 0;

static inline void wg_on_peer(void) { cudaSetDevice(g_peer); }
static inline void wg_on_main(void) { cudaSetDevice(g_dev); }

extern "C" int wg_peer_init(int dev) {
    if (g_dev < 0) return -1;
    if (g_peer >= 0) return g_peer == dev ? 0 : -1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || dev < 0 || dev >= n) return -1;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major * 10 + prop.minor < 75) return -1;
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (dev != g_dev) cudaDeviceEnablePeerAccess(g_dev, 0);  // direct copies where the board allows
    cudaGetLastError();
    if (cudaStreamCreateWithFlags(&g_ps, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_pev_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_pev_tab, cudaEventDisableTiming) != cudaSuccess) {
        wg_on_main();
        return -1;
    }
    wg_on_main();
    if (dev != g_dev) cudaDeviceEnablePeerAccess(dev, 0);
    cudaGetLastError();
    if (cudaEventCreateWithFlags(&g_pev_x, cudaEventDisableTiming) != cudaSuccess) return -1;
    g_peer = dev;
    return 0;
}

extern "C" int wg_peer_device(void) { return g_peer; }

// Free memory on the peer, for sizing its arena.
extern "C" int wg_peer_mem_info(long long *free_bytes, long long *total_bytes) {
    if (g_peer < 0) return -1;
    wg_on_peer();
    size_t f = 0, t = 0;
    const cudaError_t e = cudaMemGetInfo(&f, &t);
    wg_on_main();
    if (e != cudaSuccess) return -1;
    *free_bytes = (long long)f;
    *total_bytes = (long long)t;
    return 0;
}

extern "C" void *wg_peer_alloc(size_t bytes) {
    if (g_peer < 0) return NULL;
    wg_on_peer();
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        p = NULL;
    }
    wg_on_main();
    return p;
}

// Host bytes into peer memory (a blob read from the RAM tier or the drive).
extern "C" int wg_peer_copy_in(void *dst, const void *src, size_t bytes) {
    if (g_peer < 0) return -1;
    wg_on_peer();
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_ps);
    const cudaError_t w = e == cudaSuccess ? cudaStreamSynchronize(g_ps) : e;
    wg_on_main();
    return w == cudaSuccess ? 0 : -1;
}

// Card 0 memory into peer memory: an expert card 0 evicts moves over instead
// of being dropped. Synchronous, ordered after everything queued on card 0's
// stream (the slot's last readers), so the slot may be refilled afterwards.
extern "C" int wg_peer_from_main(void *dst, const void *src, size_t bytes) {
    if (g_peer < 0) return -1;
    // The peer slot being overwritten may still be read by the last queued
    // peer work: wait for it (recorded at the end of every `wg_peer_moe`).
    if (g_ptab_host_m > 0 && cudaStreamWaitEvent(g_stream, g_pev_done, 0) != cudaSuccess) return -1;
    if (cudaMemcpyPeerAsync(dst, g_peer, src, g_dev, bytes, g_stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
}

static int wg_peer_grow(int m, int hidden, int inter) {
    if (m <= g_pcap_m && hidden <= g_pcap_hidden && inter <= g_pcap_inter) return 0;
    m = m > g_pcap_m ? m : g_pcap_m;
    hidden = hidden > g_pcap_hidden ? hidden : g_pcap_hidden;
    inter = inter > g_pcap_inter ? inter : g_pcap_inter;
    cudaFree(g_px); cudaFree(g_pgu); cudaFree(g_ph); cudaFree(g_pys); cudaFree(g_py); cudaFree(g_pw);
    cudaFree(g_ptab);
    g_px = g_pgu = g_ph = g_pys = g_py = g_pw = NULL;
    g_ptab = NULL;
    g_pcap_m = g_pcap_hidden = g_pcap_inter = 0;
    if (cudaMalloc(&g_px, (size_t)hidden * 4) != cudaSuccess ||
        cudaMalloc(&g_pgu, (size_t)2 * m * inter * 4) != cudaSuccess ||
        cudaMalloc(&g_ph, (size_t)m * inter * 4) != cudaSuccess ||
        cudaMalloc(&g_pys, (size_t)m * hidden * 4) != cudaSuccess ||
        cudaMalloc(&g_py, (size_t)hidden * 4) != cudaSuccess ||
        cudaMalloc(&g_pw, (size_t)m * 4) != cudaSuccess ||
        cudaMalloc(&g_ptab, (size_t)6 * m * 8) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    g_pcap_m = m;
    g_pcap_hidden = hidden;
    g_pcap_inter = inter;
    return 0;
}

// Queue `m` peer-resident experts on the row `x0` (card 0, `hidden` floats,
// produced on card 0's stream). `tab` is host memory, per expert
// `[gate_q, gate_s, up_q, up_s, down_q, down_s]` addresses on the peer; `w`
// their routing weights. Returns at once; `wg_peer_join` collects the sum.
extern "C" int wg_peer_moe(const float *x0, const unsigned long long *tab, const float *w, int m,
                           int hidden, int inter, int log2group) {
    if (g_peer < 0 || m <= 0) return -1;
    if (g_py0_cap < hidden) {
        cudaFree(g_py0);
        g_py0 = NULL;
        g_py0_cap = 0;
        if (cudaMalloc(&g_py0, (size_t)hidden * 4) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        g_py0_cap = hidden;
    }
    if (cudaEventRecord(g_pev_x, g_stream) != cudaSuccess) return -1;
    // The last call's tables must have left the host buffers before they are
    // rewritten (the copies are asynchronous); that was early in its queue.
    if (g_ptab_host_m > 0 && cudaEventSynchronize(g_pev_tab) != cudaSuccess) return -1;
    if (g_ptab_host_m < m) {
        cudaFreeHost(g_ptab_host);
        cudaFreeHost(g_pw_host);
        g_ptab_host = NULL;
        g_pw_host = NULL;
        g_ptab_host_m = 0;
        if (cudaMallocHost(&g_ptab_host, (size_t)6 * m * 8) != cudaSuccess ||
            cudaMallocHost(&g_pw_host, (size_t)m * 4) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        g_ptab_host_m = m;
    }
    unsigned long long *lay = g_ptab_host;
    memcpy(g_pw_host, w, (size_t)m * 4);
    // The tables in the order the grouped launches read them (as devdec lays
    // out its own): gate/up interleaved q, then their s, then down q, down s.
    for (int e = 0; e < m; ++e) {
        const unsigned long long *t = tab + 6 * e;
        lay[2 * e] = t[0];
        lay[2 * e + 1] = t[2];
        lay[2 * m + 2 * e] = t[1];
        lay[2 * m + 2 * e + 1] = t[3];
        lay[4 * m + e] = t[4];
        lay[5 * m + e] = t[5];
    }
    wg_on_peer();
    int rc = wg_peer_grow(m, hidden, inter);
    cudaStream_t s0 = g_stream;
    if (rc == 0) {
        g_stream = g_ps;
        rc = (cudaStreamWaitEvent(g_ps, g_pev_x, 0) == cudaSuccess &&
              cudaMemcpyPeerAsync(g_px, g_peer, x0, g_dev, (size_t)hidden * 4, g_ps) == cudaSuccess &&
              cudaMemcpyAsync(g_ptab, lay, (size_t)6 * m * 8, cudaMemcpyHostToDevice, g_ps) == cudaSuccess &&
              cudaMemcpyAsync(g_pw, g_pw_host, (size_t)m * 4, cudaMemcpyHostToDevice, g_ps) == cudaSuccess &&
              cudaEventRecord(g_pev_tab, g_ps) == cudaSuccess &&
              cudaMemsetAsync(g_py, 0, (size_t)hidden * 4, g_ps) == cudaSuccess)
                 ? 0
                 : -1;
        if (rc == 0) rc = wg_d_q4_grouped(g_ptab, g_ptab + 2 * m, 2 * m, inter, hidden, log2group, g_px, g_pgu);
        if (rc == 0) rc = wg_d_silu_mul_pairs(g_pgu, g_ph, m, inter);
        if (rc == 0) rc = wg_d_q4_grouped_x(g_ptab + 4 * m, g_ptab + 5 * m, m, hidden, inter, log2group, g_ph, g_pys);
        if (rc == 0) rc = wg_d_wsum(g_py, g_pys, g_pw, m, hidden, NULL);
        if (rc == 0 && cudaMemcpyPeerAsync(g_py0, g_dev, g_py, g_peer, (size_t)hidden * 4, g_ps) != cudaSuccess) rc = -1;
        if (rc == 0 && cudaEventRecord(g_pev_done, g_ps) != cudaSuccess) rc = -1;
        g_stream = s0;
    }
    wg_on_main();
    if (rc != 0) cudaGetLastError();
    return rc;
}

__global__ void wg_peer_add_kernel(float *acc, const float *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += y[i];
}

// Card 0's stream waits for the peer's sum and adds it into `acc` (card 0).
extern "C" int wg_peer_join(float *acc, int hidden) {
    if (g_peer < 0 || !g_py0) return -1;
    if (cudaStreamWaitEvent(g_stream, g_pev_done, 0) != cudaSuccess) return -1;
    wg_peer_add_kernel<<<(hidden + 255) / 256, 256, 0, g_stream>>>(acc, g_py0, hidden);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// The GatedDeltaNet decode step, split across blocks: grid (value heads, value
// columns / 32), 256 threads = 32 columns x 8 key slices. Each thread holds its
// slice of one state column in registers, so the state is read once and written
// once (the one-block-per-head kernel read it twice, one dependent row at a time).
//
// `S'^T q` is computed from the *old* state: S' = d*S + k delta^T, so
// S'^T q = d*(S^T q) + delta*(k.q) — one pass gives both reductions.
//
// With `wb`/`wa` (bf16 [nvh][hidden]) the block computes b[h] and a[h] itself
// from `xn` (two 32-row GEMVs that were launches of their own); otherwise it
// reads them from `b`/`a`. Writes the step's output *before* the gated norm,
// which needs the whole head and runs as `wg_d_gated_norm`.
#define WG_GDN_KS 8
#define WG_GDN_MAXR 32
__global__ __launch_bounds__(256) void wg_d_gdn_step2_kernel(
    const float *mixed, const float *b, const float *a, const uint16_t *wb, const uint16_t *wa,
    const float *xn, int hidden, const float *a_log, const float *dt_bias, float *state, float *out,
    int nkh, int dk, int nvh, int dv) {
    __shared__ float qn[256], kn[256];
    __shared__ float red[33];
    __shared__ float part_kv[WG_GDN_KS][32], part_sq[WG_GDN_KS][32];
    __shared__ float sc[4];
    const int h = blockIdx.x;
    const int c0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int col = tid & 31, ks = tid >> 5;
    const int hi = h * nkh / nvh;
    const int kd = nkh * dk;
    const float *q = mixed + (size_t)hi * dk;
    const float *k = mixed + kd + (size_t)hi * dk;
    const float *v = mixed + 2 * kd + (size_t)h * dv;

    float sq = 0.0f, sk = 0.0f;
    for (int i = tid; i < dk; i += blockDim.x) {
        sq += q[i] * q[i];
        sk += k[i] * k[i];
    }
    sq = wg_block_sum(sq, red);
    sk = wg_block_sum(sk, red);
    float bh, ah;
    if (wb) {
        float pb = 0.0f, pa = 0.0f;
        const uint16_t *rb = wb + (size_t)h * hidden, *ra = wa + (size_t)h * hidden;
        for (int i = tid; i < hidden; i += blockDim.x) {
            pb += __uint_as_float(((unsigned)rb[i]) << 16) * xn[i];
            pa += __uint_as_float(((unsigned)ra[i]) << 16) * xn[i];
        }
        bh = wg_block_sum(pb, red);
        ah = wg_block_sum(pa, red);
    } else {
        bh = b[h];
        ah = a[h];
    }
    const float iq = 1.0f / sqrtf(sq + 1e-6f), ik = 1.0f / sqrtf(sk + 1e-6f);
    const float qscale = 1.0f / sqrtf((float)dk);
    for (int i = tid; i < dk; i += blockDim.x) {
        qn[i] = q[i] * iq * qscale;
        kn[i] = k[i] * ik;
    }
    if (tid == 0) {
        const float xa = ah + dt_bias[h];
        const float sp = (xa > 20.0f) ? xa : logf(1.0f + expf(xa));
        sc[0] = 1.0f / (1.0f + expf(-bh));          // beta
        sc[1] = expf(-expf(a_log[h]) * sp);          // decay
    }
    __syncthreads();
    // k.q over the whole key head (the delta's contribution to S'^T q).
    if (ks == 0 && col == 0) {
        float kq = 0.0f;
        for (int i = 0; i < dk; ++i) kq += kn[i] * qn[i];
        sc[2] = kq;
    }
    const float beta = sc[0], decay = sc[1];

    const int c = c0 + col;
    const int per = dk / WG_GDN_KS;  // rows per slice (dk % 8 == 0, checked by the launcher)
    const int r0 = ks * per;
    float *st = state + (size_t)h * dk * dv;
    float reg[WG_GDN_MAXR];
    float pkv = 0.0f, psq = 0.0f;
    if (c < dv) {
#pragma unroll 4
        for (int r = 0; r < per; ++r) {
            const float s = st[(size_t)(r0 + r) * dv + c];
            reg[r] = s;
            pkv += s * kn[r0 + r];
            psq += s * qn[r0 + r];
        }
    }
    part_kv[ks][col] = pkv * decay;
    part_sq[ks][col] = psq * decay;
    __syncthreads();
    float kvm = 0.0f, sqm = 0.0f;
#pragma unroll
    for (int j = 0; j < WG_GDN_KS; ++j) {
        kvm += part_kv[j][col];
        sqm += part_sq[j][col];
    }
    if (c < dv) {
        const float delta = (v[c] - kvm) * beta;
#pragma unroll 4
        for (int r = 0; r < per; ++r) st[(size_t)(r0 + r) * dv + c] = reg[r] * decay + kn[r0 + r] * delta;
        if (ks == 0) out[(size_t)h * dv + c] = sqm + delta * sc[2];
    }
}

extern "C" int wg_d_gdn_step2(const float *mixed, const float *b, const float *a, const uint16_t *wb,
                              const uint16_t *wa, const float *xn, int hidden, const float *a_log,
                              const float *dt_bias, float *state, float *out, int nkh, int dk,
                              int nvh, int dv) {
    if (dk <= 0 || dk > 256 || dk % WG_GDN_KS != 0 || dk / WG_GDN_KS > WG_GDN_MAXR || dv <= 0 ||
        nvh <= 0 || nkh <= 0)
        return -2;
    if ((wb == NULL) != (wa == NULL) || (wb == NULL && (b == NULL || a == NULL))) return -2;
    dim3 grid((unsigned)nvh, (unsigned)((dv + 31) / 32));
    wg_d_gdn_step2_kernel<<<grid, 256, 0, g_stream>>>(mixed, b, a, wb, wa, xn, hidden, a_log, dt_bias,
                                                      state, out, nkh, dk, nvh, dv);
    return 0;
}

// The GatedDeltaNet output norm: per value head, RMSNorm * weight * silu(z).
__global__ void wg_d_gated_norm_kernel(float *o, const float *z, const float *w, int dv, float eps, int sig) {
    __shared__ float red[33];
    float *row = o + (size_t)blockIdx.x * dv;
    const float *zr = z + (size_t)blockIdx.x * dv;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dv; i += blockDim.x) ss += row[i] * row[i];
    ss = wg_block_sum(ss, red);
    const float scale = 1.0f / sqrtf(ss / (float)dv + eps);
    for (int i = threadIdx.x; i < dv; i += blockDim.x)
        row[i] = row[i] * scale * w[i] * (sig ? 1.0f / (1.0f + expf(-zr[i])) : wg_silu(zr[i]));
}

extern "C" int wg_d_gated_norm(float *o, const float *z, const float *w, int nvh, int dv, float eps) {
    if (nvh <= 0 || dv <= 0) return -2;
    const int t = dv >= 1024 ? 1024 : ((dv + 31) / 32) * 32;
    wg_d_gated_norm_kernel<<<nvh, t, 0, g_stream>>>(o, z, w, dv, eps, 0);
    return 0;
}
extern "C" int wg_d_gated_norm_ex(float *o, const float *z, const float *w, int nvh, int dv, float eps, int sig) {
    if (nvh <= 0 || dv <= 0) return -2;
    const int t = dv >= 1024 ? 1024 : ((dv + 31) / 32) * 32;
    wg_d_gated_norm_kernel<<<nvh, t, 0, g_stream>>>(o, z, w, dv, eps, sig);
    return 0;
}

// ---- sparse-attention selector (blocks::qsa on the card) ----------------------
// scores[b] = sum_h relu(q_h . blocks[b]) / sqrt(dim); one thread per block.
__global__ void wg_d_qsa_scores_k(const float *q, const float *blocks, int n, int heads, int dim, float *out) {
    extern __shared__ float qs[];
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    const float *kb = blocks + (size_t)b * dim;
    float s = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float d = 0.0f;
        for (int i = 0; i < dim; ++i) d += qs[h * dim + i] * kb[i];
        s += fmaxf(d, 0.0f);
    }
    out[b] = s / sqrtf((float)dim);
}

extern "C" int wg_d_qsa_scores(const float *q, const float *blocks, int n, int heads, int dim, float *out) {
    if (n <= 0) return 0;
    wg_d_qsa_scores_k<<<(n + 127) / 128, 128, (size_t)heads * dim * sizeof(float), g_stream>>>(q, blocks, n, heads, dim, out);
    return 0;
}

// dst row r = src row idx[r], rows of `words` 32-bit words.
__global__ void wg_d_gather_rows_k(const unsigned *src, unsigned *dst, const int *idx, int n, int words) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n * words) return;
    const long r = i / words, w = i % words;
    dst[i] = src[(size_t)idx[r] * words + w];
}

extern "C" int wg_d_gather_rows(const void *src, void *dst, const int *idx, int n, int row_bytes) {
    if (n <= 0) return 0;
    if (row_bytes % 4 != 0) return -2;
    const int words = row_bytes / 4;
    const long total = (long)n * words;
    wg_d_gather_rows_k<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>((const unsigned *)src, (unsigned *)dst, idx, n, words);
    return 0;
}

// ---- hyper-connections (blocks::hyper on the card) ---------------------------
// prepare: streams normed (per-stream rmsnorm launches), m = down_inject . hn,
// m[:low] = silu(m[:low] / hc), mix = up . m[:low], then
// branch = mean_s hn[s] * sigmoid(mix[s]). inject: hx[s] += 2 sigmoid(c[s]/hc) y.

__global__ void wg_d_hc_mid_kernel(float *m, int low, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < low) m[i] = wg_silu(m[i] * inv_hc);
}

extern "C" int wg_d_hc_mid(float *m, int low, int hc) {
    wg_d_hc_mid_kernel<<<(low + 255) / 256, 256, 0, g_stream>>>(m, low, 1.0f / (float)hc);
    return 0;
}

// `zero` (optional) is cleared: the block that follows accumulates into it.
__global__ void wg_d_hc_mix_kernel(const float *hn, const float *mix, float *branch, float *zero,
                                   int hc, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const float g = 1.0f / (1.0f + expf(-mix[(size_t)s * h + i]));
        acc += hn[(size_t)s * h + i] * g;
    }
    branch[i] = acc / (float)hc;
    if (zero) zero[i] = 0.0f;
}

extern "C" int wg_d_hc_mix(const float *hn, const float *mix, float *branch, float *zero, int hc, int h) {
    wg_d_hc_mix_kernel<<<(h + 255) / 256, 256, 0, g_stream>>>(hn, mix, branch, zero, hc, h);
    return 0;
}

__global__ void wg_d_hc_inject_kernel(float *hx, const float *y, const float *coef, int hc, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * h) return;
    const int s = i / h;
    const float w = 2.0f / (1.0f + expf(-coef[s] / (float)hc));
    hx[i] += w * y[i - s * h];
}

extern "C" int wg_d_hc_inject(float *hx, const float *y, const float *coef, int hc, int h) {
    wg_d_hc_inject_kernel<<<(hc * h + 255) / 256, 256, 0, g_stream>>>(hx, y, coef, hc, h);
    return 0;
}

// --- a whole GatedDeltaNet layer of a prefill, rows kept on the card ---------------
//
// The layer used to send its rows across the bus five times: x up for the
// in-projections, the n x 8192 qkv and n x 4096 z projections down, both up
// again for the scan, the gated output down, and up once more for the
// out-projection. Here x goes up once, the projections land where the scan
// reads them, and only the n x hidden result (plus the state and the last few
// pre-conv rows the host keeps as conv history) comes home. The GEMMs are the
// same tensor-core kernel the batched host path calls, on the same 4-bit
// copies, so the numerics are that path's.

static float *g_gl_x = NULL, *g_gl_xs = NULL, *g_gl_res = NULL, *g_gl_w = NULL;
static size_t g_gl_wcap = 0;
static __half *g_gl_xh = NULL;
static size_t g_gl_xcap = 0, g_gl_xscap = 0, g_gl_rescap = 0, g_gl_xhcap = 0;

extern "C" {

int wg_gdn_layer_prefill(const float *x_host, int n, int hidden, const void *wq, const float *ws,
                         const void *zq, const float *zs, const void *oq, const float *os,
                         int lg_q, int lg_z, int lg_o, const float *histb, const float *conv, const float *bb,
                         const float *aa, const float *a_log, const float *dt_bias,
                         const float *norm, float *state, int cd, int taps, int nkh, int nvh,
                         int dk, int dv, float eps, float *res_host, float *tail_host,
                         const float *x_dev, float *r_dev, const float *wb, const float *wa) {
    // `x_dev`: the rows are already on the card (the residual stream's normed
    // rows) and nothing is uploaded. `r_dev`: add the result into that device
    // residual instead of sending it home. `wb`/`wa` (host f32, [nvh][hidden]):
    // run the gate projections here too, instead of taking `bb`/`aa`.
    if (n <= 0 || dk <= 0 || dv <= 0 || dv > 1024 || taps <= 0 || nvh <= 0 || nkh <= 0) return -2;
    const int vd = nvh * dv;
    if ((hidden & 31) || (vd & 31) || (cd & 31) || lg_q < 5 || lg_z < 5 || lg_o < 5) return -2;
    if ((wb == NULL) != (wa == NULL) || (!wb && (!bb || !aa))) return -2;
    if (wg_streams() != 0) return -1;
    int cw, ks, threads;
    size_t smem;
    if (const int rc = wg_gdn_scan_cfg(dk, dv, &cw, &ks, &threads, &smem)) return rc;
    const int hist = taps - 1;
    const size_t sz_mixed = (size_t)n * cd, sz_hist = (size_t)hist * cd;
    const size_t sz_conv = (size_t)cd * taps, sz_ba = (size_t)n * nvh;
    const size_t sz_state = (size_t)nvh * dk * dv, sz_o = (size_t)n * vd;
    const size_t total =
        sz_mixed + sz_hist + sz_conv + 2 * sz_ba + 2 * (size_t)nvh + dv + sz_state + 4;
    const size_t xn = (size_t)n * hidden, wide = (size_t)n * (vd > hidden ? vd : hidden);
    if (PF_GROW(g_pf_a, g_pf_acap, total * sizeof(float)) ||
        PF_GROW(g_pf_b, g_pf_bcap, sz_o * sizeof(float)) ||
        PF_GROW(g_pf_c, g_pf_ccap, sz_mixed * sizeof(float)) ||
        PF_GROW(g_pf_d, g_pf_dcap, sz_o * sizeof(float)) ||
        PF_GROW(g_gl_x, g_gl_xcap, xn * sizeof(float)) ||
        PF_GROW(g_gl_xh, g_gl_xhcap, wide * sizeof(__half)) ||
        PF_GROW(g_gl_xs, g_gl_xscap, (size_t)n * sizeof(float)) ||
        PF_GROW(g_gl_res, g_gl_rescap, xn * sizeof(float))) {
        return -1;
    }
    float *d_mixed = g_pf_a, *d_hist = d_mixed + sz_mixed, *d_conv = d_hist + sz_hist;
    float *d_b = d_conv + sz_conv, *d_a = d_b + sz_ba, *d_alog = d_a + sz_ba;
    float *d_dtb = d_alog + nvh, *d_norm = d_dtb + nvh, *d_state = d_norm + dv;
    struct Up {
        float *d;
        const float *h;
        size_t n;
    };
    const Up ups[] = {
        {d_hist, histb, sz_hist},       {d_conv, conv, sz_conv},
        {d_b, bb, bb ? sz_ba : 0},      {d_a, aa, aa ? sz_ba : 0},    {d_alog, a_log, (size_t)nvh},
        {d_dtb, dt_bias, (size_t)nvh},  {d_norm, norm, (size_t)dv},   {d_state, state, sz_state},
    };
    const float *xin = x_dev ? x_dev : g_gl_x;
    if (!x_dev && wg_h2d_pin(g_gl_x, x_host, xn * sizeof(float)) != 0) return -1;
    for (const Up &u : ups) {
        if (u.n == 0) continue;
        if (cudaMemcpyAsync(u.d, u.h, u.n * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
            cudaSuccess) {
            return -1;
        }
    }
    if (wb) {
        const size_t wn = (size_t)nvh * hidden;
        if (PF_GROW(g_gl_w, g_gl_wcap, 2 * wn * sizeof(float)) ||
            cudaMemcpyAsync(g_gl_w, wb, wn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
                cudaSuccess ||
            cudaMemcpyAsync(g_gl_w + wn, wa, wn * sizeof(float), cudaMemcpyHostToDevice,
                            g_stream) != cudaSuccess) {
            return -1;
        }
        dim3 gb((unsigned)((nvh + SG_BM - 1) / SG_BM), (unsigned)((n + SG_BN - 1) / SG_BN));
        wg_sgemm_kernel<<<gb, 256, 0, g_stream>>>(g_gl_w, xin, d_b, nvh, hidden, n);
        wg_sgemm_kernel<<<gb, 256, 0, g_stream>>>(g_gl_w + wn, xin, d_a, nvh, hidden, n);
    }
    static int timing = -1;
    if (timing < 0) timing = getenv("WEAVER_GDN_TIMING") != NULL;
    cudaEvent_t ev[6];
    if (timing) {
        for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], g_stream);
    }
    // In-projections, straight into the scan's buffers.
    wg_x_prep(n, xin, g_gl_xh, g_gl_xs, hidden);
    // Each projection has its own group size: the registry picks 128 when
    // the column count allows it and 32 otherwise, so in- and out-projections
    // of one layer can differ.
    auto ngr = [](int cols, int lg) { return (cols + (1 << lg) - 1) >> lg; };
    dim3 gq((unsigned)((cd + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_q4_gemm_launch(wq, ws, g_gl_xh, g_gl_xs, d_mixed, NULL, cd,
                                               hidden, n, ngr(hidden, lg_q), lg_q);
    dim3 gz((unsigned)((vd + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_q4_gemm_launch(zq, zs, g_gl_xh, g_gl_xs, g_pf_b, NULL, vd, hidden,
                                               n, ngr(hidden, lg_z), lg_z);
    if (timing) cudaEventRecord(ev[1], g_stream);
    // The scan, as `wg_gdn_prefill` runs it.
    wg_gdn_conv_k<<<(unsigned)((sz_mixed + 255) / 256), 256, 0, g_stream>>>(
        d_mixed, d_hist, d_conv, g_pf_c, n, cd, taps);
    const long nw = (long)n * nkh;
    wg_gdn_norm_k<<<(unsigned)((nw * 32 + 255) / 256), 256, 0, g_stream>>>(g_pf_c, n, cd, nkh, dk);
    const bool chunk = wg_gdn_chunk_ok(dk, dv, cd, nkh, nvh);
    if (chunk) {
        wg_gdn_gates_log_k<<<(unsigned)((sz_ba + 255) / 256), 256, 0, g_stream>>>(d_b, d_a, d_alog,
                                                                                  d_dtb, n, nvh);
    } else {
        wg_gdn_gates_k<<<(unsigned)((sz_ba + 255) / 256), 256, 0, g_stream>>>(d_b, d_a, d_alog,
                                                                              d_dtb, n, nvh);
    }
    if (timing) cudaEventRecord(ev[2], g_stream);
    if (chunk) {
        wg_gdn_chunk_run(g_pf_c, d_b, d_a, g_pf_d, d_state, n, cd, nkh, nvh, g_stream);
    } else {
        wg_gdn_scan<<<(unsigned)(nvh * (dv / cw)), (unsigned)threads, smem, g_stream>>>(
            g_pf_c, d_b, d_a, g_pf_d, d_state, n, cd, nkh, nvh, dk, dv, cw, ks);
    }
    if (timing) cudaEventRecord(ev[3], g_stream);
    const long no = (long)n * nvh;
    wg_gdn_out_k<<<(unsigned)((no * 32 + 255) / 256), 256, 0, g_stream>>>(g_pf_d, g_pf_b, d_norm,
                                                                         n, nvh, dv, eps, g_gdn_sig);
    // Out-projection.
    wg_x_prep(n, g_pf_b, g_gl_xh, g_gl_xs, vd);
    dim3 go((unsigned)((hidden + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
    wg_q4_gemm_launch(oq, os, g_gl_xh, g_gl_xs, g_gl_res, NULL, hidden,
                                               vd, n, ngr(vd, lg_o), lg_o);
    if (timing) {
        cudaEventRecord(ev[4], g_stream);
        cudaStreamSynchronize(g_stream);
        float t01, t12, t23, t34;
        cudaEventElapsedTime(&t01, ev[0], ev[1]);
        cudaEventElapsedTime(&t12, ev[1], ev[2]);
        cudaEventElapsedTime(&t23, ev[2], ev[3]);
        cudaEventElapsedTime(&t34, ev[3], ev[4]);
        fprintf(stderr, "GDNLAYER n %d inproj %.2f pre %.2f scan %.2f out+proj %.2f ms\n", n, t01, t12, t23, t34);
        for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
    }
    const int tail = n < hist ? n : hist;
    if (cudaMemcpyAsync(state, d_state, sz_state * sizeof(float), cudaMemcpyDeviceToHost,
                        g_stream) != cudaSuccess ||
        (tail > 0 &&
         cudaMemcpyAsync(tail_host, d_mixed + (size_t)(n - tail) * cd,
                         (size_t)tail * cd * sizeof(float), cudaMemcpyDeviceToHost,
                         g_stream) != cudaSuccess)) {
        return -1;
    }
    if (r_dev) {
        // Into the device residual: nothing of the result crosses the bus.
        if (wg_add_dev(r_dev, g_gl_res, xn) != 0) return -1;
        return (int)cudaStreamSynchronize(g_stream);
    }
    // The result last, through the pinned bounce (it waits for everything above).
    return wg_d2h_pin(res_host, g_gl_res, xn * sizeof(float), 0);
}

void wg_gdn_layer_release(void) {
    float **f[] = {&g_gl_x, &g_gl_xs, &g_gl_res};
    size_t *c[] = {&g_gl_xcap, &g_gl_xscap, &g_gl_rescap};
    for (int i = 0; i < 3; ++i) {
        if (*f[i]) cudaFree(*f[i]);
        *f[i] = NULL;
        *c[i] = 0;
    }
    if (g_gl_xh) cudaFree(g_gl_xh);
    g_gl_xh = NULL;
    g_gl_xhcap = 0;
}

}  // extern "C"

extern "C" {

// The error a launch left behind, without clearing it (0 = none), and its text.
int wg_peek_error(const char **msg) {
    const cudaError_t e = cudaPeekAtLastError();
    if (msg) *msg = cudaGetErrorString(e);
    return (int)e;
}

}  // extern "C"

// --- a full-attention layer of a prefill, rows kept on the card ---------------------
//
// The q/k/v projections, their per-head norms and RoPE, the KV append, the
// attention and the out-projection, with only x going up and the n x hidden
// result coming home. The host path moved the n x (nh * stride) query rows
// down after the projection and back up for the attention, and the attention
// output down and up again for o_proj; at 131k tokens that traffic and the
// host's per-row norms and rotations were most of the attention stage that was
// not the attention kernel.
//
// The rotation angles are the host's: the caller computes each row's cos/sin
// table with the formula `math::rope_inplace_yarn` uses, so the device applies
// the same numbers. The GEMMs are the batched host path's kernel on the same
// 4-bit copies; the norms are `wg_d_rmsnorm_kernel`, as the device decode uses.

// The layer stages through the four shared prefill buffers rather than its
// own: on a card whose expert cache leaves ~250 MiB, nine more allocations
// next to the GDN layers' were refused, and the layer fell back to the host.
// Bound once per sub-batch, in stage one, for both stages:
//   a = q   [n][nh * stride]
//   c = k [n][kd] | v [n][kd] | x [n][hidden] | res [n][hidden] | cs | norms | xs
//       | xh (fp16, [n][max(hidden, qd)])
//   d = o   [n][qd]
// b belongs to the attention runner. Stage two must not grow any of them.
static float *g_gq_x = NULL, *g_gq_q = NULL, *g_gq_k = NULL, *g_gq_v = NULL, *g_gq_o = NULL;
static float *g_gq_xs = NULL, *g_gq_res = NULL, *g_gq_cs = NULL, *g_gq_nw = NULL;
static __half *g_gq_xh = NULL;
static int g_gq_rows = 0;

// The name of the buffer the card last refused, for the caller's log.
static const char *g_pf_failed = NULL;

static int wg_gq_bind(int n, int hidden, int qw, int kd, int qd, int half, int hd) {
    const size_t rows = (size_t)n;
    const size_t c_floats = rows * kd * 2 + rows * hidden * 2 + rows * 2 * half + 2 * (size_t)hd +
                            rows + (rows * (size_t)(hidden > qd ? hidden : qd) + 1) / 2 + 64;
    if (PF_GROW(g_pf_a, g_pf_acap, rows * qw * sizeof(float))) {
        g_pf_failed = "attention q (prefill buffer a)";
        return -1;
    }
    if (PF_GROW(g_pf_c, g_pf_ccap, c_floats * sizeof(float))) {
        g_pf_failed = "attention k/v/x/res (prefill buffer c)";
        return -1;
    }
    if (PF_GROW(g_pf_d, g_pf_dcap, rows * qd * sizeof(float))) {
        g_pf_failed = "attention output (prefill buffer d)";
        return -1;
    }
    // The attention runner's own buffer (output, m, l), so that stage two, which
    // runs after this sub-batch's KV is appended, allocates nothing and a
    // refusal can only come here, before anything was written.
    const size_t nh_ = (size_t)qd / (size_t)hd;
    if (PF_GROW(g_pf_b, g_pf_bcap, (rows * qd + rows * nh_ * 2) * sizeof(float))) {
        g_pf_failed = "attention scratch (prefill buffer b)";
        return -1;
    }
    float *c = g_pf_c;
    g_gq_q = g_pf_a;
    g_gq_k = c;
    c += rows * kd;
    g_gq_v = c;
    c += rows * kd;
    g_gq_x = c;
    c += rows * hidden;
    g_gq_res = c;
    c += rows * hidden;
    g_gq_cs = c;
    c += rows * 2 * half;
    g_gq_nw = c;
    c += 2 * hd;
    g_gq_xs = c;
    c += rows;
    // fp16 needs 16-byte alignment for the GEMM's vector loads.
    c = (float *)(((uintptr_t)c + 15) & ~(uintptr_t)15);
    g_gq_xh = (__half *)c;
    g_gq_o = g_pf_d;
    g_gq_rows = n;
    return 0;
}

// Rotate the pair (i, i + half) of each head of each row by that row's table
// `cs[row] = [cos(half), sin(half)]`. One block per (row, head).
__global__ void wg_pf_rope_rows(float *__restrict__ x, int heads_per_row, int stride,
                                const float *__restrict__ cs, int half) {
    const int g = blockIdx.x;
    const int row = g / heads_per_row;
    float *b = x + (size_t)g * stride;
    const float *t = cs + (size_t)row * 2 * half;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float c = t[i], sn = t[half + i];
        const float a = b[i], q = b[i + half];
        b[i] = a * c - q * sn;
        b[i + half] = q * c + a * sn;
    }
}

extern "C" {

// Stage one: x -> q, k, v with norms and RoPE, all left on the card. `qn`/`kn`
// are per-head norm weights (hd floats) or NULL; `cs` is `[n][2 * half]`.
// On success `*kdev`/`*vdev` hold `[n][nkv][hd]` f32 keys (post-norm, post-
// RoPE, unrotated) and values, for the KV mirror's append.
int wg_gqa_proj(const float *x_host, int n, int hidden, const void *wq, const float *sq,
                int lgq, const void *wk, const float *sk, int lgk, const void *wv,
                const float *sv, int lgv, const float *qn, const float *kn, int nh, int nkv,
                int hd, int stride, const float *cs, int half, float eps, float **kdev,
                float **vdev, const float *x_dev) {
    if (n <= 0 || (hidden & 31) || hd <= 0 || nh % nkv || lgq < 5 || lgk < 5 || lgv < 5) return -2;
    if (wg_streams() != 0) return -1;
    const int qw = nh * stride, kd = nkv * hd;
    const size_t xn = (size_t)n * hidden;
    if (wg_gq_bind(n, hidden, qw, kd, nh * hd, half, hd) != 0) return -1;
    const float *xin = x_dev ? x_dev : g_gq_x;
    if ((!x_dev && wg_h2d_pin(g_gq_x, x_host, xn * sizeof(float)) != 0) ||
        (half > 0 && cudaMemcpyAsync(g_gq_cs, cs, (size_t)n * 2 * half * sizeof(float),
                                     cudaMemcpyHostToDevice, g_stream) != cudaSuccess) ||
        (qn && cudaMemcpyAsync(g_gq_nw, qn, hd * sizeof(float), cudaMemcpyHostToDevice,
                               g_stream) != cudaSuccess) ||
        (kn && cudaMemcpyAsync(g_gq_nw + hd, kn, hd * sizeof(float), cudaMemcpyHostToDevice,
                               g_stream) != cudaSuccess)) {
        return -1;
    }
    auto ngr = [](int cols, int lg) { return (cols + (1 << lg) - 1) >> lg; };
    wg_x_prep(n, xin, g_gq_xh, g_gq_xs, hidden);
    const unsigned nt = (unsigned)((n + GM_BN - 1) / GM_BN);
    wg_q4_gemm_launch(
        wq, sq, g_gq_xh, g_gq_xs, g_gq_q, NULL, qw, hidden, n, ngr(hidden, lgq), lgq);
    wg_q4_gemm_launch(
        wk, sk, g_gq_xh, g_gq_xs, g_gq_k, NULL, kd, hidden, n, ngr(hidden, lgk), lgk);
    wg_q4_gemm_launch(
        wv, sv, g_gq_xh, g_gq_xs, g_gq_v, NULL, kd, hidden, n, ngr(hidden, lgv), lgv);
    // Per-head norms, in place (the kernel reduces before it writes).
    if (qn) {
        wg_d_rmsnorm_kernel<<<(unsigned)(n * nh), 128, 0, g_stream>>>(g_gq_q, g_gq_q, g_gq_nw, hd,
                                                                    stride, eps);
    }
    if (kn) {
        wg_d_rmsnorm_kernel<<<(unsigned)(n * nkv), 128, 0, g_stream>>>(g_gq_k, g_gq_k,
                                                                     g_gq_nw + hd, hd, hd, eps);
    }
    if (half > 0) {
        wg_pf_rope_rows<<<(unsigned)(n * nh), 64, 0, g_stream>>>(g_gq_q, nh, stride, g_gq_cs, half);
        wg_pf_rope_rows<<<(unsigned)(n * nkv), 64, 0, g_stream>>>(g_gq_k, nkv, hd, g_gq_cs, half);
    }
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    *kdev = g_gq_k;
    *vdev = g_gq_v;
    return 0;
}

// Stage two, after the caller appended K/V to the mirror: rotate q for an
// 8-bit mirror, attend over the mirror in place from the device queries, then
// o_proj; `res` (`[n][hidden]`) is the only thing that comes home.
int wg_gqa_attn_out(int n, int qpos0, const void *k, const void *v, const void *ks,
                    const void *vs, int kvtype, int nh, int nkv, int hd, int stride, float scale,
                    int gated, int rotate, const void *wo, const float *so, int lgo, int hidden,
                    float *res_host, int qsub, float *r_dev) {
    if (n <= 0 || lgo < 5 || (hidden & 31)) return -2;
    if (wg_streams() != 0) return -1;
    const int qd = nh * hd;
    // Stage one bound the buffers for exactly these rows.
    if (n != g_gq_rows || !g_gq_q || !g_gq_o || !g_gq_res) return -2;
    if (rotate && wg_d_rotq(g_gq_q, n * nh, stride, hd) != 0) return -1;
    int rc = -2;
    switch (hd) {
        case 64:
            rc = wg_fa_dispatch<64>(g_gq_q, n, qpos0, k, v, ks, vs, 1, kvtype, nh, nkv, stride,
                                    scale, gated, g_gq_o, qsub, 1, 1, 1);
            break;
        case 128:
            rc = wg_fa_dispatch<128>(g_gq_q, n, qpos0, k, v, ks, vs, 1, kvtype, nh, nkv, stride,
                                     scale, gated, g_gq_o, qsub, 1, 1, 1);
            break;
        case 256:
            rc = wg_fa_dispatch<256>(g_gq_q, n, qpos0, k, v, ks, vs, 1, kvtype, nh, nkv, stride,
                                     scale, gated, g_gq_o, qsub, 1, 1, 1);
            break;
    }
    if (rc != 0) return rc;
    wg_x_prep(n, g_gq_o, g_gq_xh, g_gq_xs, qd);
    const int ng = (qd + (1 << lgo) - 1) >> lgo;
    wg_q4_gemm_launch(wo, so, g_gq_xh, g_gq_xs, g_gq_res, NULL, hidden, qd, n, ng, lgo);
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (r_dev) {
        if (wg_add_dev(r_dev, g_gq_res, (size_t)n * hidden) != 0) return -1;
        return (int)cudaStreamSynchronize(g_stream);
    }
    return wg_d2h_pin(res_host, g_gq_res, (size_t)n * hidden * sizeof(float), 0);
}

// The buffers are the shared prefill buffers (`wg_prefill_release` frees
// them); only the aliases are dropped here.
void wg_gqa_layer_release(void) {
    g_gq_x = g_gq_q = g_gq_k = g_gq_v = g_gq_o = g_gq_xs = g_gq_res = g_gq_cs = g_gq_nw = NULL;
    g_gq_xh = NULL;
    g_gq_rows = 0;
}

// Which buffer the card last refused (and forget it), or NULL.
const char *wg_pf_failed(void) {
    const char *f = g_pf_failed;
    g_pf_failed = NULL;
    return f;
}

}  // extern "C"

// --- a prefill chunk's residual stream, kept on the card --------------------------
//
// `R` is the chunk's residual stream and `N` the normed rows a layer reads.
// The layers read `N` and add into `R` in place, so between the chunk's upload
// and its download nothing but the router's logits crosses the bus.

static float *g_rs = NULL, *g_rn = NULL, *g_rsw = NULL, *g_rst = NULL;
static size_t g_rscap = 0, g_rncap = 0, g_rswcap = 0, g_rstcap = 0;
static int g_rs_n = 0, g_rs_h = 0;

extern "C" {

int wg_rs_begin(const float *x_host, int n, int hidden) {
    if (n <= 0 || hidden <= 0) return -2;
    if (wg_streams() != 0) return -1;
    const size_t xn = (size_t)n * hidden;
    if (PF_GROW(g_rs, g_rscap, xn * sizeof(float)) || PF_GROW(g_rn, g_rncap, xn * sizeof(float)) ||
        PF_GROW(g_rsw, g_rswcap, (size_t)hidden * sizeof(float))) {
        g_pf_failed = "residual stream";
        return -1;
    }
    if (wg_h2d_pin(g_rs, x_host, xn * sizeof(float)) != 0) return -1;
    g_rs_n = n;
    g_rs_h = hidden;
    return 0;
}

// N = rmsnorm(R) * w, row by row.
int wg_rs_norm(const float *w_host, float eps) {
    if (g_rs_n <= 0) return -2;
    if (cudaMemcpyAsync(g_rsw, w_host, (size_t)g_rs_h * sizeof(float), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess) {
        return -1;
    }
    wg_d_rmsnorm_kernel<<<(unsigned)g_rs_n, 256, 0, g_stream>>>(g_rs, g_rn, g_rsw, g_rs_h, g_rs_h,
                                                                eps);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Replace R with host rows (the caller added a host-computed result into a
// downloaded copy). Allocates nothing on the card, so a fallback that runs
// because the card refused memory cannot itself be refused.
// Overwrite the normed rows: a stream model writes each block's input here.
int wg_rs_upload_normed(const float *x_host) {
    if (g_rs_n <= 0) return -2;
    const size_t xn = (size_t)g_rs_n * g_rs_h;
    if (wg_h2d_pin(g_rn, x_host, xn * sizeof(float)) != 0) return -1;
    return (int)cudaStreamSynchronize(g_stream);
}

int wg_rs_upload(const float *x_host) {
    if (g_rs_n <= 0) return -2;
    const size_t xn = (size_t)g_rs_n * g_rs_h;
    if (wg_h2d_pin(g_rs, x_host, xn * sizeof(float)) != 0) return -1;
    return (int)cudaStreamSynchronize(g_stream);
}

// The normed rows, for a layer that has to run on the host.
int wg_rs_normed_host(float *out_host) {
    if (g_rs_n <= 0) return -2;
    return wg_d2h_pin(out_host, g_rn, (size_t)g_rs_n * g_rs_h * sizeof(float), 0);
}

// The residual stream, home.
int wg_rs_download(float *out_host) {
    if (g_rs_n <= 0) return -2;
    return wg_d2h_pin(out_host, g_rs, (size_t)g_rs_n * g_rs_h * sizeof(float), 0);
}

void wg_rs_ptrs(float **r, float **nrm) {
    *r = g_rs;
    *nrm = g_rn;
}

void wg_rs_end(void) {
    g_rs_n = 0;
}

// `out[t*rows + r] = w[r] . x[t]` with `x` already on the card, f32 weights
// uploaded for the call: the router reading the residual stream's rows.
int wg_sgemm_xdev(const float *w_host, int rows, int cols, const float *x_dev, int n,
                  float *out_host) {
    if (rows <= 0 || cols <= 0 || n <= 0 || !x_dev) return -2;
    if (wg_streams() != 0) return -1;
    const size_t wn = (size_t)rows * cols, on = (size_t)n * rows;
    if (PF_GROW(g_pf_d, g_pf_dcap, wn * sizeof(float)) ||
        PF_GROW(g_pf_b, g_pf_bcap, on * sizeof(float))) {
        g_pf_failed = "router (prefill buffers b/d)";
        return -1;
    }
    if (cudaMemcpyAsync(g_pf_d, w_host, wn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    dim3 grid((unsigned)((rows + SG_BM - 1) / SG_BM), (unsigned)((n + SG_BN - 1) / SG_BN));
    wg_sgemm_kernel<<<grid, 256, 0, g_stream>>>(g_pf_d, x_dev, g_pf_b, rows, cols, n);
    return wg_d2h_pin(out_host, g_pf_b, on * sizeof(float), 0);
}

}  // extern "C"

static void wg_rs_release(void) {
    float **f[] = {&g_rs, &g_rn, &g_rsw, &g_rst, &g_gl_w};
    size_t *c[] = {&g_rscap, &g_rncap, &g_rswcap, &g_rstcap, &g_gl_wcap};
    for (int i = 0; i < 5; ++i) {
        if (*f[i]) cudaFree(*f[i]);
        *f[i] = NULL;
        *c[i] = 0;
    }
    g_rs_n = 0;
}

// --- Inkling 2 experts: NVFP4 / MXFP8 GEMV, the author's encoding as stored ---
//
// One call runs a whole routed-MoE application for one token: the gate/up
// projection of every selected expert, the capped SwiGLU, the down projection,
// and the sum. The weights are read in the checkpoint's own packing and
// expanded inside the dot product, so nothing is re-rounded:
//
// * NVFP4: E2M1 nibbles, low nibble first (bit 3 = sign), one E4M3 scale per
//   16 inputs, and a per-expert outer scale (`amax / denominator`, in `o13`/`o2`).
// * MXFP8: E4M3 values, one UE8M0 power-of-two scale per 32 inputs.
//
// A warp owns a row and strides over its scale blocks. The sum over experts
// runs in the caller's order, so the result does not depend on scheduling.

extern "C" {

typedef struct {
    const uint8_t *p13, *s13, *p2, *s2;
    float o13, o2, w;
} WgLoopExpert;

}

__constant__ float c_loop_fp4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float loop_e4m3(uint32_t b) {
    uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? ldexpf(1.0f + (float)m * 0.125f, (int)e - 7) : ldexpf((float)m * 0.125f, -6);
    if (e == 15u && m == 7u) v = __int_as_float(0x7fc00000);
    return (b & 0x80u) ? -v : v;
}

// out[e * rows + r] = sum_c W_e[r, c] * x_e[c]; `which` selects w13 (0) or w2 (1);
// x is shared (`x_stride == 0`) or one row per expert.
//
// Four rows of the same expert per warp. The activation chunk a lane reads for
// its k-block is the same for those four rows, so it is loaded once and reused
// (the one-row form read it through L1 once per row), and four independent
// accumulator chains hide the weight-load latency that a single 4.5-iteration
// row leaves exposed. Each row's per-lane order (`b = lane; b += 32`, ascending
// k inside a block, scale applied to the block sum) and the warp reduction are
// unchanged, so the output is bit-identical to the one-row kernel.
//
// The E2M1 table moves to shared memory: its index differs per lane, and a
// `__constant__` load with a divergent address serializes (up to 16 replays per
// lookup), while 16 shared entries taken by 32 lanes conflict at most two ways.

#define LT_GEMV_ROWS 4
#define LT_GEMV_RPB (8 * LT_GEMV_ROWS)  // rows per 256-thread block

__global__ __launch_bounds__(256) void loop_gemv_kernel(int fmt, const WgLoopExpert *tab, int which, int rows,
                                                       int cols, const float *x, int x_stride, float *out) {
    __shared__ float tbl[16];
    if (threadIdx.x < 16) tbl[threadIdx.x] = c_loop_fp4[threadIdx.x];
    __syncthreads();
    const int e = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * LT_GEMV_ROWS;
    if (r0 >= rows) return;
    const WgLoopExpert t = tab[e];
    const uint8_t *p = which ? t.p2 : t.p13;
    const uint8_t *s = which ? t.s2 : t.s13;
    const float *xe = x + (size_t)e * x_stride;
    float acc[LT_GEMV_ROWS];
#pragma unroll
    for (int j = 0; j < LT_GEMV_ROWS; j++) acc[j] = 0.0f;
    if (fmt == 0) {
        const int nb = cols / 16;
        const uint8_t *pr[LT_GEMV_ROWS];
        const uint8_t *sr[LT_GEMV_ROWS];
#pragma unroll
        for (int j = 0; j < LT_GEMV_ROWS; j++) {
            const bool ok = r0 + j < rows;
            const int r = ok ? r0 + j : 0;
            pr[j] = p + (size_t)r * (cols / 2);
            sr[j] = s + (size_t)r * nb;
        }
        for (int b = lane; b < nb; b += 32) {
            const float *xb = xe + b * 16;
            float xv[16];
#pragma unroll
            for (int v = 0; v < 16; v++) xv[v] = xb[v];
#pragma unroll
            for (int j = 0; j < LT_GEMV_ROWS; j++) {
                if (r0 + j >= rows) break;
                const uint2 q = *reinterpret_cast<const uint2 *>(pr[j] + b * 8);
                float blk = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t wq = (k < 2 ? q.x : q.y) >> ((k & 1) * 16);
#pragma unroll
                    for (int n2 = 0; n2 < 4; n2++) {
                        blk += tbl[(wq >> (4 * n2)) & 15u] * xv[k * 4 + n2];
                    }
                }
                acc[j] += loop_e4m3(sr[j][b]) * blk;
            }
        }
        const float outer = which ? t.o2 : t.o13;
#pragma unroll
        for (int j = 0; j < LT_GEMV_ROWS; j++) acc[j] *= outer;
    } else if (fmt == 2) {
        // 3-bit: 32 values, 12 bytes, one f16 scale per block.
        const int nb = cols / 32;
        const uint8_t *pr[LT_GEMV_ROWS];
        const uint8_t *sr[LT_GEMV_ROWS];
#pragma unroll
        for (int j = 0; j < LT_GEMV_ROWS; j++) {
            const bool ok = r0 + j < rows;
            const int r = ok ? r0 + j : 0;
            pr[j] = p + (size_t)r * (size_t)nb * 12;
            sr[j] = s + (size_t)r * nb * 2;
        }
        for (int b = lane; b < nb; b += 32) {
            const float *xb = xe + b * 32;
            float xv[32];
#pragma unroll
            for (int v = 0; v < 32; v++) xv[v] = xb[v];
#pragma unroll
            for (int j = 0; j < LT_GEMV_ROWS; j++) {
                if (r0 + j >= rows) break;
                const uint32_t *q3 = reinterpret_cast<const uint32_t *>(pr[j] + b * 12);
                const uint32_t a = q3[0], bb = q3[1], c = q3[2];
                const uint64_t w01 = (uint64_t)a | ((uint64_t)bb << 32);
                const uint64_t w12 = (uint64_t)bb | ((uint64_t)c << 32);
                float blk = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; k++) {
                    const int bit = 3 * k, kw = bit >> 5, sh = bit & 31;
                    const uint64_t v = kw == 0 ? w01 : kw == 1 ? w12 : (uint64_t)c;
                    blk += ((float)(int)((v >> sh) & 7u) - 4.0f) * xv[k];
                }
                acc[j] += __half2float(*reinterpret_cast<const __half *>(sr[j] + b * 2)) * blk;
            }
        }
    } else {
        const int nb = cols / 32;
        const uint8_t *pr[LT_GEMV_ROWS];
        const uint8_t *sr[LT_GEMV_ROWS];
#pragma unroll
        for (int j = 0; j < LT_GEMV_ROWS; j++) {
            const bool ok = r0 + j < rows;
            const int r = ok ? r0 + j : 0;
            pr[j] = p + (size_t)r * cols;
            sr[j] = s + (size_t)r * nb;
        }
        for (int b = lane; b < nb; b += 32) {
            const float *xb = xe + b * 32;
            float xv[32];
#pragma unroll
            for (int v = 0; v < 32; v++) xv[v] = xb[v];
#pragma unroll
            for (int j = 0; j < LT_GEMV_ROWS; j++) {
                if (r0 + j >= rows) break;
                const uint4 *q4 = reinterpret_cast<const uint4 *>(pr[j] + b * 32);
                float blk = 0.0f;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint4 q = q4[h];
                    const uint32_t wv[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int k = 0; k < 4; k++) {
#pragma unroll
                        for (int n2 = 0; n2 < 4; n2++) {
                            blk += loop_e4m3((wv[k] >> (8 * n2)) & 255u) * xv[h * 16 + k * 4 + n2];
                        }
                    }
                }
                acc[j] += exp2f((float)sr[j][b] - 127.0f) * blk;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < LT_GEMV_ROWS; j++) {
        // Every lane must take part: the reduction is a full-warp shuffle.
        const float total = wg_warp_reduce(acc[j]);
        if (lane == 0 && r0 + j < rows) out[(size_t)e * rows + r0 + j] = total;
    }
}

// act[e, j] = cg tanh(g/cg) sigmoid(g) * cu tanh(u/cu) * w_e, rows interleaved g, u.
__global__ void loop_act_kernel(const WgLoopExpert *tab, int n, int inter, const float *gu, float gc,
                               float uc, float *act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * inter) return;
    int e = i / inter, j = i % inter;
    float g = gu[(size_t)e * 2 * inter + 2 * j], u = gu[(size_t)e * 2 * inter + 2 * j + 1];
    float sg = 1.0f / (1.0f + expf(-g));
    act[i] = gc * tanhf(g / gc) * sg * (uc * tanhf(u / uc)) * tab[e].w;
}

__global__ void loop_sum_kernel(int n, int d, const float *y, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float s = 0.0f;
    for (int e = 0; e < n; e++) s += y[(size_t)e * d + i];
    out[i] = s;
}


// === NATIVE EXPERTS (begin): the GGUF's own blocks, decoded inside the dot product ===
//
// An expert blob packed with `loopedtrans_pack --native` holds the GGUF's
// quantized rows as they are (gate/up rows interleaved, so a row index means the
// same thing as in the other formats). `fmt` for these is
// `0x10000 | ggml type of w13 << 8 | ggml type of w2`; the per-expert scalar
// (`ffn_*_exps.scale`) rides in `o13` / `o2`. The types:
//
//   16 IQ2_XXS  17 IQ2_XS  22 IQ2_S  18 IQ3_XXS  21 IQ3_S  19 IQ1_S  29 IQ1_M   (256-value blocks, codebooks)
//   42 Q2_0 (64 values, f16 scale, 2-bit codes)  40 NVFP4 (64 values, four UE4M3 scales, E2M1)
//   2 Q4_0  6 Q5_0  8 Q8_0  20 IQ4_NL (32-value blocks)
//   12 Q4_K  13 Q5_K  14 Q6_K  23 IQ4_XS (256-value blocks, no codebook; IQ4_* use a 16-entry table)
//
// Every type is decoded eight values at a time: `nat_dec8(row, g, ..., w)` gives
// the dequantized values `8g .. 8g+7` of a row (the same arithmetic as
// `weaver_model::gguf`), so one warp loop serves all of them: a lane takes groups
// `lane, lane + 32, ...`, multiplies by the eight activations it loaded once for
// four rows, and the warp reduces. The codebooks are copied to shared memory per
// block (a codebook lookup's index differs per lane; shared memory has no
// serialising replay like a divergent constant load).

#include "weaver_gpu_nat_tables.cuh"

#define NAT_NG(TY) ((TY) == 16 ? 256 : (TY) == 17 ? 512 : (TY) == 22 ? 1024 : (TY) == 19 ? 2048 : (TY) == 29 ? 2048 : 1)
#define NAT_NG3(TY) ((TY) == 18 ? 256 : (TY) == 21 ? 512 : 1)
#define NAT_BE(TY) (((TY) == 42 || (TY) == 40) ? 64 : ((TY) == 2 || (TY) == 6 || (TY) == 8 || (TY) == 20) ? 32 : 256)
#define NAT_BB(TY) ((TY) == 16 ? 66 : (TY) == 17 ? 74 : (TY) == 22 ? 82 : (TY) == 18 ? 98 : (TY) == 21 ? 110 : (TY) == 19 ? 50 : (TY) == 42 ? 18 : \
                    (TY) == 2 ? 18 : (TY) == 6 ? 22 : (TY) == 8 ? 34 : (TY) == 20 ? 18 : (TY) == 11 ? 110 : (TY) == 12 ? 144 : (TY) == 13 ? 176 : (TY) == 14 ? 210 : (TY) == 23 ? 136 : (TY) == 29 ? 56 : 36)

// ggml's kvalues_iq4nl.
__device__ const int8_t nat_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ggml's get_scale_min_k4 for sub-block `j` of a Q4_K / Q5_K block's 12 scale bytes.
__device__ __forceinline__ void nat_scale_min_k4(int j, const uint8_t *q, float &sc, float &mn) {
    if (j < 4) {
        sc = (float)(q[j] & 63);
        mn = (float)(q[j + 4] & 63);
    } else {
        sc = (float)((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4));
        mn = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ uint32_t nat_u16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
__device__ __forceinline__ uint32_t nat_u32(const uint8_t *p) { return nat_u16(p) | (nat_u16(p + 2) << 16); }
__device__ __forceinline__ float nat_f16(const uint8_t *p) {
    return __half2float(__ushort_as_half((unsigned short)nat_u16(p)));
}

// UE4M3 scale of an NVFP4 sub-block, already halved (ggml's `ue4m3`).
__device__ __forceinline__ float nat_ue4m3(uint32_t x) {
    if (x == 0u || x == 0x7fu) return 0.0f;
    const uint32_t e = (x >> 3) & 15u, m = x & 7u;
    const float raw = e ? ldexpf(1.0f + (float)m * 0.125f, (int)e - 7) : (float)m * ldexpf(1.0f, -9);
    return raw * 0.5f;
}

template <int TY>
__device__ __forceinline__ void nat_load_tabs(uint64_t *sg, uint32_t *sg3, uint8_t *ss) {
    const int t = threadIdx.x, nt = blockDim.x;
    if (TY == 16 || TY == 17 || TY == 22 || TY == 19 || TY == 29) {
        const uint64_t *g = TY == 16 ? nat_iq2xxs_grid : TY == 17 ? nat_iq2xs_grid : TY == 22 ? nat_iq2s_grid : nat_iq1s_grid;
        for (int i = t; i < NAT_NG(TY); i += nt) sg[i] = g[i];
    }
    if (TY == 18 || TY == 21) {
        const uint32_t *g = TY == 18 ? nat_iq3xxs_grid : nat_iq3s_grid;
        for (int i = t; i < NAT_NG3(TY); i += nt) sg3[i] = g[i];
    }
    if (TY == 16 || TY == 17 || TY == 18) {
        for (int i = t; i < 128; i += nt) ss[i] = nat_ksigns[i];
    }
    if (TY == 40) {
        for (int i = t; i < 16; i += nt) ss[i] = (uint8_t)nat_kv_fp4[i];
    }
    if (TY == 20 || TY == 23) {
        for (int i = t; i < 16; i += nt) ss[i] = (uint8_t)nat_kv_iq4nl[i];
    }
}

// Values 8g .. 8g+7 of the row starting at `row`.
template <int TY>
__device__ __forceinline__ void nat_dec8(const uint8_t *row, int g, const uint64_t *sg, const uint32_t *sg3,
                                         const uint8_t *ss, float *w) {
    if (TY == 8) {  // Q8_0: 32 int8 after the f16 scale
        const uint8_t *b = row + (g >> 2) * 34;
        const float d = nat_f16(b);
        const uint8_t *q = b + 2 + 8 * (g & 3);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const uint32_t v = nat_u16(q + j);
            w[j] = (float)(int)(int8_t)(v & 255u) * d;
            w[j + 1] = (float)(int)(int8_t)(v >> 8) * d;
        }
    } else if (TY == 2 || TY == 20) {  // Q4_0 / IQ4_NL: values 0..15 low nibbles, 16..31 high nibbles
        const uint8_t *b = row + (g >> 2) * 18;
        const int gi = g & 3, sh = (gi >> 1) * 4;
        const float d = nat_f16(b);
        const uint8_t *q = b + 2 + 8 * (gi & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t n = (q[j] >> sh) & 15u;
            w[j] = TY == 2 ? (float)((int)n - 8) * d : (float)(int)(int8_t)ss[n] * d;
        }
    } else if (TY == 6) {  // Q5_0: bit v of qh is the fifth bit of value v
        const uint8_t *b = row + (g >> 2) * 22;
        const int gi = g & 3, sh = (gi >> 1) * 4;
        const float d = nat_f16(b);
        const uint32_t qh = nat_u32(b + 2) >> (8 * gi);
        const uint8_t *q = b + 6 + 8 * (gi & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = (float)((int)(((q[j] >> sh) & 15u) | (((qh >> j) & 1u) << 4)) - 16) * d;
    } else if (TY == 23) {  // IQ4_XS
        const uint8_t *b = row + (g >> 5) * 136;
        const int gi = g & 31, ib = gi >> 2, sg = gi & 3, sh = (sg >> 1) * 4;
        const float d = nat_f16(b);
        const uint32_t ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((nat_u16(b + 2) >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)((int)ls - 32);
        const uint8_t *q = b + 8 + 16 * ib + 8 * (sg & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = dl * (float)(int)(int8_t)ss[(q[j] >> sh) & 15u];
    } else if (TY == 11) {  // Q3_K
        const uint8_t *b = row + (g >> 5) * 110;
        const int gi = g & 31;
        const int n = gi >> 4, rem = gi & 15;
        const int j = rem >> 2, h = (rem >> 1) & 1, l0 = (rem & 1) * 8;
        const int si = n * 8 + j * 2 + h;
        const float d = nat_f16(b + 108);
        const int lo6 = si < 8 ? (b[96 + si] & 15) : (b[96 + si - 8] >> 4);
        const int hi2 = (b[104 + (si & 3)] >> (2 * (si >> 2))) & 3;
        const float dl = d * (float)((lo6 | (hi2 << 4)) - 32);
        const int sh = 2 * j;
        // The high-bit mask advances once per 32 values across both 128-halves.
        const uint8_t m = (uint8_t)(1u << (j + 4 * n));
        const uint8_t *q = b + 32 + n * 32 + h * 16 + l0;
        const uint8_t *hm = b + h * 16 + l0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int lo = (q[i] >> sh) & 3;
            const int hi = (hm[i] & m) ? 0 : 4;
            w[i] = dl * (float)(lo - hi);
        }
    } else if (TY == 12) {  // Q4_K
        const uint8_t *b = row + (g >> 5) * 144;
        const int gi = g & 31, c = gi >> 3, sub = gi & 7, hi = sub >> 2;
        const float d = nat_f16(b), dm = nat_f16(b + 2);
        float sc, mn;
        nat_scale_min_k4(2 * c + hi, b + 4, sc, mn);
        const float d1 = d * sc, m1 = dm * mn;
        const uint8_t *q = b + 16 + 32 * c + 8 * (sub & 3);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = d1 * (float)((q[j] >> (4 * hi)) & 15u) - m1;
    } else if (TY == 13) {  // Q5_K
        const uint8_t *b = row + (g >> 5) * 176;
        const int gi = g & 31, c = gi >> 3, sub = gi & 7, hi = sub >> 2, l0 = 8 * (sub & 3);
        const float d = nat_f16(b), dm = nat_f16(b + 2);
        float sc, mn;
        nat_scale_min_k4(2 * c + hi, b + 4, sc, mn);
        const float d1 = d * sc, m1 = dm * mn;
        const uint8_t *q = b + 48 + 32 * c + l0, *qh = b + 16 + l0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t v = ((q[j] >> (4 * hi)) & 15u) | (((qh[j] >> (2 * c + hi)) & 1u) << 4);
            w[j] = d1 * (float)v - m1;
        }
    } else if (TY == 14) {  // Q6_K
        const uint8_t *b = row + (g >> 5) * 210;
        const int gi = g & 31, h = gi >> 4, gj = gi & 15, qd = gj >> 2, l0 = 8 * (gj & 3);
        const float d = nat_f16(b + 208);
        const float dl = d * (float)(int)(int8_t)b[192 + 8 * h + (l0 >> 4) + 2 * qd];
        const uint8_t *ql = b + 64 * h + 32 * (qd & 1) + l0, *qh = b + 128 + 32 * h + l0;
        const int sl = 4 * (qd >> 1), sh = 2 * qd;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t v = ((ql[j] >> sl) & 15u) | (((qh[j] >> sh) & 3u) << 4);
            w[j] = dl * (float)((int)v - 32);
        }
    } else if (TY == 42) {
        const uint8_t *b = row + (g >> 3) * 18;
        const int gi = g & 7;
        const float d = nat_f16(b);
        const uint32_t q = nat_u16(b + 2 + 2 * gi);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = (float)((int)((q >> (2 * j)) & 3u) - 1) * d;
    } else if (TY == 40) {
        const uint8_t *b = row + (g >> 3) * 36;
        const int gi = g & 7, s = gi >> 1, hs = (gi & 1) * 4;
        const float d = nat_ue4m3(b[s]);
        const uint32_t lo = nat_u32(b + 4 + 8 * s), hi = nat_u32(b + 8 + 8 * s);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t word = j < 4 ? lo : hi;
            w[j] = (float)(int)(int8_t)ss[(word >> (8 * (j & 3) + hs)) & 15u] * d;
        }
    } else if (TY == 16) {
        const uint8_t *b = row + (g >> 5) * 66;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const float d = nat_f16(b);
        const uint32_t a0 = nat_u32(b + 2 + 8 * ib), a1 = nat_u32(b + 6 + 8 * ib);
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        const uint64_t gr = sg[(a0 >> (8 * l)) & 255u];
        const uint32_t sn = ss[(a1 >> (7 * l)) & 127u];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = db * (float)((gr >> (8 * j)) & 255u);
            w[j] = (sn >> j) & 1u ? -v : v;
        }
    } else if (TY == 17) {
        const uint8_t *b = row + (g >> 5) * 74;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const float d = nat_f16(b);
        const uint32_t q = nat_u16(b + 2 + 2 * (4 * ib + l)), sc = b[66 + ib];
        const float db = d * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15u)) * 0.25f;
        const uint64_t gr = sg[q & 511u];
        const uint32_t sn = ss[q >> 9];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = db * (float)((gr >> (8 * j)) & 255u);
            w[j] = (sn >> j) & 1u ? -v : v;
        }
    } else if (TY == 22) {
        const uint8_t *b = row + (g >> 5) * 82;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const float d = nat_f16(b);
        const uint32_t sc = b[74 + ib], qh = b[66 + ib];
        const float db = d * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15u)) * 0.25f;
        const uint64_t gr = sg[b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u)];
        const uint32_t sn = b[34 + 4 * ib + l];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = db * (float)((gr >> (8 * j)) & 255u);
            w[j] = (sn >> j) & 1u ? -v : v;
        }
    } else if (TY == 18) {
        const uint8_t *b = row + (g >> 5) * 98;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const float d = nat_f16(b);
        const uint32_t aux = nat_u32(b + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t sn = ss[(aux >> (7 * l)) & 127u];
        const uint32_t g1 = sg3[b[2 + 8 * ib + 2 * l]], g2 = sg3[b[2 + 8 * ib + 2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float v1 = db * (float)((g1 >> (8 * j)) & 255u), v2 = db * (float)((g2 >> (8 * j)) & 255u);
            w[j] = (sn >> j) & 1u ? -v1 : v1;
            w[j + 4] = (sn >> (j + 4)) & 1u ? -v2 : v2;
        }
    } else if (TY == 21) {
        const uint8_t *b = row + (g >> 5) * 110;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const float d = nat_f16(b);
        const uint32_t sc = b[106 + (ib >> 1)], h = b[66 + ib];
        const float db = d * (float)(1 + 2 * (int)((ib & 1) == 0 ? (sc & 15u) : (sc >> 4)));
        const uint32_t g1 = sg3[b[2 + 8 * ib + 2 * l] | ((h << (8 - 2 * l)) & 256u)];
        const uint32_t g2 = sg3[b[2 + 8 * ib + 2 * l + 1] | ((h << (7 - 2 * l)) & 256u)];
        const uint32_t sn = b[74 + 4 * ib + l];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float v1 = db * (float)((g1 >> (8 * j)) & 255u), v2 = db * (float)((g2 >> (8 * j)) & 255u);
            w[j] = (sn >> j) & 1u ? -v1 : v1;
            w[j + 4] = (sn >> (j + 4)) & 1u ? -v2 : v2;
        }
    } else if (TY == 29) {  // IQ1_M: 8 bytes of packed scales after the 48 of qs/qh
        const uint8_t *b = row + (g >> 5) * 56;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const uint32_t sc0 = nat_u16(b + 48), sc1 = nat_u16(b + 50);
        const uint32_t sc2 = nat_u16(b + 52), sc3 = nat_u16(b + 54);
        // The fp16 block scale is stored as one nibble in each scale word.
        const uint32_t sbits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
        const float d = __half2float(__ushort_as_half((unsigned short)sbits));
        const uint32_t scw = ib < 2 ? sc0 : ib < 4 ? sc1 : ib < 6 ? sc2 : sc3;
        const int shift = 6 * (ib & 1);
        const float dl1 = d * (float)(2 * ((scw >> shift) & 7u) + 1);
        const float dl2 = d * (float)(2 * ((scw >> (shift + 3)) & 7u) + 1);
        const float dl = l < 2 ? dl1 : dl2;
        const uint8_t qh = b[32 + 2 * ib + (l >> 1)];
        const uint32_t idx = (uint32_t)b[4 * ib + l] | (((uint32_t)qh << (8 - 4 * (l & 1))) & 0x700u);
        const float delta = ((l & 1) ? (qh & 0x80u) : (qh & 0x08u)) ? -0.125f : 0.125f;
        const uint64_t gr = sg[idx];
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = dl * ((float)(int)(int8_t)((gr >> (8 * j)) & 255u) + delta);
    } else {  // 19, IQ1_S
        const uint8_t *b = row + (g >> 5) * 50;
        const int gi = g & 31, ib = gi >> 2, l = gi & 3;
        const float d = nat_f16(b);
        const uint32_t qh = nat_u16(b + 34 + 2 * ib);
        const float dl = d * (float)(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint64_t gr = sg[b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8)];
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = dl * ((float)(int)(int8_t)((gr >> (8 * j)) & 255u) + delta);
    }
}

// out[e * rows + r] = outer_e * sum_c W_e[r, c] * x_e[c]; same contract as
// `loop_gemv_kernel` (four rows a warp, `which` picks w13 or w2).
template <int TY>
__global__ __launch_bounds__(256) void nat_gemv_kernel(const WgLoopExpert *tab, int which, int rows, int cols,
                                                      const float *x, int x_stride, float *out) {
    __shared__ uint64_t sg[NAT_NG(TY)];
    __shared__ uint32_t sg3[NAT_NG3(TY)];
    __shared__ uint8_t ss[128];
    nat_load_tabs<TY>(sg, sg3, ss);
    __syncthreads();
    const int e = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * LT_GEMV_ROWS;
    if (r0 >= rows) return;
    const WgLoopExpert t = tab[e];
    const uint8_t *p = which ? t.p2 : t.p13;
    const float *xe = x + (size_t)e * x_stride;
    const size_t rb = (size_t)(cols / NAT_BE(TY)) * NAT_BB(TY);
    const uint8_t *pr[LT_GEMV_ROWS];
#pragma unroll
    for (int j = 0; j < LT_GEMV_ROWS; j++) pr[j] = p + (size_t)(r0 + j < rows ? r0 + j : 0) * rb;
    float acc[LT_GEMV_ROWS];
#pragma unroll
    for (int j = 0; j < LT_GEMV_ROWS; j++) acc[j] = 0.0f;
    for (int g = lane; g < cols / 8; g += 32) {
        float xv[8];
        const float4 xa = *reinterpret_cast<const float4 *>(xe + g * 8), xb = *reinterpret_cast<const float4 *>(xe + g * 8 + 4);
        xv[0] = xa.x; xv[1] = xa.y; xv[2] = xa.z; xv[3] = xa.w;
        xv[4] = xb.x; xv[5] = xb.y; xv[6] = xb.z; xv[7] = xb.w;
#pragma unroll
        for (int j = 0; j < LT_GEMV_ROWS; j++) {
            if (r0 + j >= rows) break;
            float w[8];
            nat_dec8<TY>(pr[j], g, sg, sg3, ss, w);
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k++) s += w[k] * xv[k];
            acc[j] += s;
        }
    }
    const float outer = which ? t.o2 : t.o13;
#pragma unroll
    for (int j = 0; j < LT_GEMV_ROWS; j++) {
        const float total = wg_warp_reduce(acc[j]);
        if (lane == 0 && r0 + j < rows) out[(size_t)e * rows + r0 + j] = total * outer;
    }
}

// --- nat2: the decode-bound batch-1 kernel for the Inkling types ---------------------
//
// The kernel above spends ~60 instructions a weight (byte loads of unaligned fields,
// a table lookup per sign, an int-to-float convert per value, four rows' state in
// registers). This one is built the other way round:
//   * a lane owns a UNIT (32 values of an IQ2_* / IQ1_S block, 64 of a Q2_0 block, 16 of an
//     NVFP4 block) and reads that unit's bytes with a handful of 16-bit loads; L lanes
//     share a row (8, or 2 for Q2_0), so a warp works on 32 / L rows and every lane's
//     loop is the same length (no idle lanes at the row end);
//   * x for the expert is staged once per block in shared memory, float4 slots XOR-swizzled
//     so the L lanes of a row read distinct banks, and every row of the block reuses it;
//   * bytes become floats with PRMT + the 2^23 trick (one PRMT builds 0x4B0000uu, one FADD
//     takes the bias off: no I2F, which runs a quarter rate); a sign is a byte mask from a
//     shared table applied to four values at once, ((g ^ m) + (m & 0x01010101)), and the
//     per-sub-block scale multiplies the unit's partial sum once instead of every weight;
//   * the grid / sign / code tables are shared memory (one lookup per 8 weights).
// Rounding differs from `nat_gemv_kernel` only by where the scale multiplies (a few ulp).
#define NAT2_L(TY) ((TY) == 42 ? 2 : 8)
#define NAT2_UNIT(TY) ((TY) == 42 ? 64 : (TY) == 40 ? 16 : 32)
#define NAT2_OK(TY) ((TY) == 16 || (TY) == 17 || (TY) == 22 || (TY) == 19 || (TY) == 42 || (TY) == 40)

__device__ __forceinline__ float nat2_fb(uint32_t u, int j) {
    // u's byte j is (value + 128): 0x4B0000uu is 2^23 + uu exactly.
    switch (j) {
        case 0: return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
        case 1: return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
        case 2: return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
        default: return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
    }
}
// A byte of `t` in 0..3 as (code - 1): Q2_0's values.
__device__ __forceinline__ float nat2_fc(uint32_t t, int j) {
    switch (j) {
        case 0: return __int_as_float(__byte_perm(t, 0x4B000000u, 0x7540)) - 8388609.0f;
        case 1: return __int_as_float(__byte_perm(t, 0x4B000000u, 0x7541)) - 8388609.0f;
        case 2: return __int_as_float(__byte_perm(t, 0x4B000000u, 0x7542)) - 8388609.0f;
        default: return __int_as_float(__byte_perm(t, 0x4B000000u, 0x7543)) - 8388609.0f;
    }
}
// Four unsigned grid bytes `g` with a 0x00 / 0xFF mask per byte `m`: the four signed values + 128.
__device__ __forceinline__ uint32_t nat2_sgn4(uint32_t g, uint32_t m) {
    return (g ^ m ^ 0x80808080u) + (m & 0x01010101u);
}
__device__ __forceinline__ float nat2_dot4(uint32_t u, const float4 &x) {
    return (nat2_fb(u, 0) * x.x + nat2_fb(u, 1) * x.y) + (nat2_fb(u, 2) * x.z + nat2_fb(u, 3) * x.w);
}
// 8 grid bytes (gr) with sign masks (mm.x low four, mm.y high four) against x[0..7].
__device__ __forceinline__ float nat2_dot8(uint64_t gr, uint2 mm, const float4 &xa, const float4 &xb) {
    return nat2_dot4(nat2_sgn4((uint32_t)gr, mm.x), xa) + nat2_dot4(nat2_sgn4((uint32_t)(gr >> 32), mm.y), xb);
}
__device__ __forceinline__ uint32_t nat2_ld16(const uint8_t *p) { return (uint32_t)__ldg(reinterpret_cast<const unsigned short *>(p)); }
__device__ __forceinline__ float nat2_ue4m3(uint32_t x) {
    if (x == 0u || x == 0x7fu) return 0.0f;
    const uint32_t e = (x >> 3) & 15u, m = x & 7u;
    const float raw = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0.001953125f;
    return raw * 0.5f;
}
__device__ __forceinline__ uint32_t nat2_expand4(uint32_t bits) {  // 4 bits -> 0x00/0xFF per byte
    return (((bits >> 0) & 1u) * 0xFFu) | (((bits >> 1) & 1u) * 0xFF00u) | (((bits >> 2) & 1u) * 0xFF0000u) | (((bits >> 3) & 1u) * 0xFF000000u);
}

// Rows per lane (x read once per unit, applied to RR rows), warps per block.
// Measured (bench/nat_gemv_bench.cu): four rows a lane for the codebook types and NVFP4; Q2_0 is
// table-lookup bound and does best with one.
#ifndef NAT2_RRX
#define NAT2_RRX 4
#endif
#define NAT2_RR_OF(TY) ((TY) == 42 ? 1 : NAT2_RRX)
#define NAT2_NW(TY) 8
#define NAT2_ROWS_PER_BLOCK(TY) (NAT2_NW(TY) * (32 / NAT2_L(TY)) * NAT2_RR_OF(TY))

template <int TY>
__global__ __launch_bounds__(32 * NAT2_NW(TY)) void nat2_gemv_kernel(const WgLoopExpert *tab, int which, int rows, int cols,
                                                                   const float *x, int x_stride, float *out, float gc, float uc) {
    constexpr int UNIT = NAT2_UNIT(TY), L = NAT2_L(TY), R = 32 / L, RR = NAT2_RR_OF(TY), SPU = UNIT / 4, NT = 32 * NAT2_NW(TY);
    __shared__ uint64_t sg[NAT_NG(TY)];
    __shared__ uint2 mk[(TY == 16 || TY == 17) ? 128 : TY == 22 ? 256 : 1];
    __shared__ float2 l2[TY == 40 ? 256 : 1];
    extern __shared__ float4 sx[];  // cols / 4 float4, swizzled; then cols / 8 floats of group sums (IQ1_S)
    const int tid = threadIdx.x;
    if (TY == 16 || TY == 17 || TY == 22 || TY == 19 || TY == 29) {
        const uint64_t *g = TY == 16 ? nat_iq2xxs_grid : TY == 17 ? nat_iq2xs_grid : TY == 22 ? nat_iq2s_grid : nat_iq1s_grid;
        for (int i = tid; i < NAT_NG(TY); i += NT) sg[i] = g[i];
    }
    if (TY == 16 || TY == 17) {
        for (int i = tid; i < 128; i += NT) {
            const uint32_t sn = nat_ksigns[i];
            mk[i] = make_uint2(nat2_expand4(sn & 15u), nat2_expand4(sn >> 4));
        }
    }
    if (TY == 22) {
        for (int i = tid; i < 256; i += NT) mk[i] = make_uint2(nat2_expand4((uint32_t)i & 15u), nat2_expand4((uint32_t)i >> 4));
    }
    if (TY == 40) {
        for (int i = tid; i < 256; i += NT) l2[i] = make_float2((float)nat_kv_fp4[i & 15], (float)nat_kv_fp4[i >> 4]);
    }
    const int e = blockIdx.y;
    const WgLoopExpert t = tab[e];
    {
        const float4 *xe4 = reinterpret_cast<const float4 *>(x + (size_t)e * x_stride);
        if (TY == 42) {
            // Q2_0 is decoded 16 values a 32-bit word: the word's four (2-bit) fields at bit 2s hold values s, s+4, s+8,
            // s+12, so slot s of a word's four float4 holds x[s + 4m]: staged transposed, contiguous after the decode.
            const float *xe = x + (size_t)e * x_stride;
            for (int i = tid; i < cols / 4; i += NT) {
                const int u = i / SPU, k = i % SPU;
                float r[4];
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const int j = u * UNIT + (k >> 2) * 16 + (k & 3) + 4 * m;
                    if (gc > 0.0f) {
                        const float gv = xe[2 * j], uv = xe[2 * j + 1];
                        const float sg = 1.0f / (1.0f + expf(-gv));
                        r[m] = gc * tanhf(gv / gc) * sg * (uc * tanhf(uv / uc)) * t.w;
                    } else {
                        r[m] = xe[j];
                    }
                }
                sx[u * SPU + (k ^ (u & (SPU - 1)))] = make_float4(r[0], r[1], r[2], r[3]);
            }
        } else if (gc > 0.0f) {
            // Fused activation: x is the gate/up rows (interleaved g, u) and the staged vector is
            // act[j] = gc tanh(g/gc) sigmoid(g) * uc tanh(u/uc) * w_e, the expression `loop_act_kernel` uses.
            for (int i = tid; i < cols / 4; i += NT) {
                const int u = i / SPU, k = i % SPU;
                const float4 a = xe4[2 * i], b = xe4[2 * i + 1];
                const float gg[4] = {a.x, a.z, b.x, b.z}, uu[4] = {a.y, a.w, b.y, b.w};
                float r[4];
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const float sg = 1.0f / (1.0f + expf(-gg[m]));
                    r[m] = gc * tanhf(gg[m] / gc) * sg * (uc * tanhf(uu[m] / uc)) * t.w;
                }
                sx[u * SPU + (k ^ (u & (SPU - 1)))] = make_float4(r[0], r[1], r[2], r[3]);
            }
        } else {
            for (int i = tid; i < cols / 4; i += NT) {
                const int u = i / SPU, k = i % SPU;
                sx[u * SPU + (k ^ (u & (SPU - 1)))] = xe4[i];
            }
        }
    }
    __syncthreads();
    if (TY == 19) {
        // Group sums of the staged vector (so they are of the activation when it is fused).
        float *ss8 = reinterpret_cast<float *>(sx + cols / 4);
        for (int g = tid; g < cols / 8; g += NT) {
            const int i0 = 2 * g, i1 = 2 * g + 1;
            const int u0 = i0 / SPU, k0 = i0 % SPU, u1 = i1 / SPU, k1 = i1 % SPU;
            const float4 a = sx[u0 * SPU + (k0 ^ (u0 & (SPU - 1)))], b = sx[u1 * SPU + (k1 ^ (u1 & (SPU - 1)))];
            ss8[g] = (a.x + a.y) + (a.z + a.w) + ((b.x + b.y) + (b.z + b.w));
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, rsub = lane / L, lu = lane % L;
    const int rbase = (blockIdx.x * NAT2_NW(TY) + warp) * (R * RR);
    if (rbase >= rows) return;
    const uint8_t *p = which ? t.p2 : t.p13;
    const float outer = which ? t.o2 : t.o13;
    const size_t rb = (size_t)(cols / NAT_BE(TY)) * NAT_BB(TY);
    const int nu = cols / UNIT;
    const uint8_t *rp[RR];
    float acc[RR];
#pragma unroll
    for (int rr = 0; rr < RR; rr++) {
        const int row = rbase + rr * R + rsub;
        rp[rr] = p + (size_t)(row < rows ? row : rows - 1) * rb;
        acc[rr] = 0.0f;
    }
#pragma unroll 3
    for (int u = lu; u < nu; u += L) {
        const float4 *xu = sx + u * SPU;
        const int sw = u & (SPU - 1);
        if (TY == 16) {
            const int ib = u & 7;
            float d[RR];
            uint32_t a0[RR], a1[RR];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) {
                const uint8_t *b = rp[rr] + (u >> 3) * 66;
                d[rr] = __half2float(__ushort_as_half((unsigned short)nat2_ld16(b)));
                const uint8_t *q = b + 2 + 8 * ib;
                a0[rr] = nat2_ld16(q) | (nat2_ld16(q + 2) << 16);
                a1[rr] = nat2_ld16(q + 4) | (nat2_ld16(q + 6) << 16);
            }
            float s[RR];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) s[rr] = 0.0f;
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const float4 xa = xu[(2 * l) ^ sw], xb = xu[(2 * l + 1) ^ sw];
#pragma unroll
                for (int rr = 0; rr < RR; rr++) s[rr] += nat2_dot8(sg[(a0[rr] >> (8 * l)) & 255u], mk[(a1[rr] >> (7 * l)) & 127u], xa, xb);
            }
#pragma unroll
            for (int rr = 0; rr < RR; rr++) acc[rr] += d[rr] * (0.5f + (float)(a1[rr] >> 28)) * 0.25f * s[rr];
        } else if (TY == 17) {
            const int ib = u & 7;
            float d[RR];
            uint32_t sc[RR], q[RR][4];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) {
                const uint8_t *b = rp[rr] + (u >> 3) * 74;
                d[rr] = __half2float(__ushort_as_half((unsigned short)nat2_ld16(b)));
                sc[rr] = __ldg(b + 66 + ib);
#pragma unroll
                for (int l = 0; l < 4; l++) q[rr][l] = nat2_ld16(b + 2 + 8 * ib + 2 * l);
            }
            float s[RR][4];
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const float4 xa = xu[(2 * l) ^ sw], xb = xu[(2 * l + 1) ^ sw];
#pragma unroll
                for (int rr = 0; rr < RR; rr++) s[rr][l] = nat2_dot8(sg[q[rr][l] & 511u], mk[q[rr][l] >> 9], xa, xb);
            }
#pragma unroll
            for (int rr = 0; rr < RR; rr++)
                acc[rr] += d[rr] * 0.25f * ((0.5f + (float)(sc[rr] & 15u)) * (s[rr][0] + s[rr][1]) + (0.5f + (float)(sc[rr] >> 4)) * (s[rr][2] + s[rr][3]));
        } else if (TY == 22) {
            const int ib = u & 7;
            float d[RR];
            uint32_t qs[RR], sn[RR], qh[RR], sc[RR];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) {
                const uint8_t *b = rp[rr] + (u >> 3) * 82;
                d[rr] = __half2float(__ushort_as_half((unsigned short)nat2_ld16(b)));
                qs[rr] = nat2_ld16(b + 2 + 4 * ib) | (nat2_ld16(b + 4 + 4 * ib) << 16);
                sn[rr] = nat2_ld16(b + 34 + 4 * ib) | (nat2_ld16(b + 36 + 4 * ib) << 16);
                qh[rr] = __ldg(b + 66 + ib);
                sc[rr] = __ldg(b + 74 + ib);
            }
            float s[RR][4];
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const float4 xa = xu[(2 * l) ^ sw], xb = xu[(2 * l + 1) ^ sw];
#pragma unroll
                for (int rr = 0; rr < RR; rr++) {
                    const uint32_t gi = ((qs[rr] >> (8 * l)) & 255u) | ((qh[rr] << (8 - 2 * l)) & 0x300u);
                    s[rr][l] = nat2_dot8(sg[gi], mk[(sn[rr] >> (8 * l)) & 255u], xa, xb);
                }
            }
#pragma unroll
            for (int rr = 0; rr < RR; rr++)
                acc[rr] += d[rr] * 0.25f * ((0.5f + (float)(sc[rr] & 15u)) * (s[rr][0] + s[rr][1]) + (0.5f + (float)(sc[rr] >> 4)) * (s[rr][2] + s[rr][3]));
        } else if (TY == 19) {
            const int ib = u & 7;
            const float *ss8 = reinterpret_cast<const float *>(sx + cols / 4);
            float dl[RR], delta[RR], s[RR];
            uint32_t qs[RR], qh[RR];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) {
                const uint8_t *b = rp[rr] + (u >> 3) * 50;
                const float d = __half2float(__ushort_as_half((unsigned short)nat2_ld16(b)));
                qs[rr] = nat2_ld16(b + 2 + 4 * ib) | (nat2_ld16(b + 4 + 4 * ib) << 16);
                qh[rr] = nat2_ld16(b + 34 + 2 * ib);
                dl[rr] = d * (float)(2 * ((qh[rr] >> 12) & 7u) + 1);
                delta[rr] = (qh[rr] & 0x8000u) ? -0.125f : 0.125f;
                s[rr] = 0.0f;
            }
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const float4 xa = xu[(2 * l) ^ sw], xb = xu[(2 * l + 1) ^ sw];
                const float sx8 = ss8[u * 4 + l];
#pragma unroll
                for (int rr = 0; rr < RR; rr++) {
                    const uint64_t gr = sg[((qs[rr] >> (8 * l)) & 255u) | (((qh[rr] >> (3 * l)) & 7u) << 8)];
                    s[rr] += nat2_dot4((uint32_t)gr ^ 0x80808080u, xa) + nat2_dot4((uint32_t)(gr >> 32) ^ 0x80808080u, xb) + delta[rr] * sx8;
                }
            }
#pragma unroll
            for (int rr = 0; rr < RR; rr++) acc[rr] += dl[rr] * s[rr];
        } else if (TY == 42) {
            float d[RR], s[RR];
            const uint8_t *b[RR];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) {
                b[rr] = rp[rr] + u * 18;
                d[rr] = __half2float(__ushort_as_half((unsigned short)nat2_ld16(b[rr])));
                s[rr] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t w[RR];
#pragma unroll
                for (int rr = 0; rr < RR; rr++) w[rr] = nat2_ld16(b[rr] + 2 + 4 * i) | (nat2_ld16(b[rr] + 4 + 4 * i) << 16);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 xs = xu[(4 * i + q) ^ sw];
#pragma unroll
                    for (int rr = 0; rr < RR; rr++) {
                        const uint32_t tt = (w[rr] >> (2 * q)) & 0x03030303u;
                        s[rr] += (nat2_fc(tt, 0) * xs.x + nat2_fc(tt, 1) * xs.y) + (nat2_fc(tt, 2) * xs.z + nat2_fc(tt, 3) * xs.w);
                    }
                }
            }
#pragma unroll
            for (int rr = 0; rr < RR; rr++) acc[rr] += d[rr] * s[rr];
        } else {  // 40, NVFP4: 16 values of a block, scale byte s, 8 bytes (low nibbles = values 0..7, high = 8..15)
            const int sb = u & 3;
            const float4 x0 = xu[0 ^ sw], x1 = xu[1 ^ sw], x2 = xu[2 ^ sw], x3 = xu[3 ^ sw];
#pragma unroll
            for (int rr = 0; rr < RR; rr++) {
                const uint8_t *b = rp[rr] + (u >> 2) * 36;
                const float d = nat2_ue4m3(__ldg(b + sb));
                const uint32_t lo = __ldg(reinterpret_cast<const unsigned int *>(b + 4 + 8 * sb)),
                               hi = __ldg(reinterpret_cast<const unsigned int *>(b + 8 + 8 * sb));
                float s = 0.0f;
                {
                    const float2 c0 = l2[lo & 255u], c1 = l2[(lo >> 8) & 255u], c2 = l2[(lo >> 16) & 255u], c3 = l2[lo >> 24];
                    s += ((c0.x * x0.x + c1.x * x0.y) + (c2.x * x0.z + c3.x * x0.w)) + ((c0.y * x2.x + c1.y * x2.y) + (c2.y * x2.z + c3.y * x2.w));
                }
                {
                    const float2 c0 = l2[hi & 255u], c1 = l2[(hi >> 8) & 255u], c2 = l2[(hi >> 16) & 255u], c3 = l2[hi >> 24];
                    s += ((c0.x * x1.x + c1.x * x1.y) + (c2.x * x1.z + c3.x * x1.w)) + ((c0.y * x3.x + c1.y * x3.y) + (c2.y * x3.z + c3.y * x3.w));
                }
                acc[rr] += d * s;
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < RR; rr++) {
        float a = acc[rr];
#pragma unroll
        for (int o = 1; o < L; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        const int row = rbase + rr * R + rsub;
        if (lu == 0 && row < rows) out[(size_t)e * rows + row] = a * outer;
    }
}

#define NAT_DISPATCH(ty, K, grid, blk, ...)                                     \
    switch (ty) {                                                                   \
        case 16: K<16><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 17: K<17><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 18: K<18><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 19: K<19><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 21: K<21><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 22: K<22><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 29: K<29><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 40: K<40><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 2: K<2><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;               \
        case 6: K<6><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;               \
        case 8: K<8><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;               \
        case 12: K<12><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 13: K<13><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 14: K<14><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 20: K<20><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 23: K<23><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 11: K<11><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 42: K<42><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        default: return -1;                                                         \
    }

// True when `nat_gemv` will take the nat2 kernel for a w`which` GEMV of this shape (and so can
// fold the activation into its input staging: pass gc > 0 and the gate/up rows as x).
static bool nat2_eligible(int ty, int cols, int x_stride) {
    // Only "1" selects the old kernel: WEAVER_NAT_OLD=0 must not (it used to,
    // since any value counted, which turned an A/B into old-vs-old).
    static const bool old_kernel = [] { const char *e = getenv("WEAVER_NAT_OLD"); return e && e[0] == '1'; }();
    return !old_kernel && NAT2_OK(ty) && cols % (NAT2_UNIT(ty) * NAT2_L(ty)) == 0 && (x_stride % 4) == 0;
}

static int nat_gemv(int ty, int n, const WgLoopExpert *tab, int which, int rows, int cols, const float *x,
                    int x_stride, float *out, float gc = 0.0f, float uc = 0.0f) {
    if (nat2_eligible(ty, cols, x_stride)) {
        const int rpb = NAT2_ROWS_PER_BLOCK(ty);
        dim3 g2((rows + rpb - 1) / rpb, n);
        const int nth = 32 * NAT2_NW(ty);
        const size_t sm = (size_t)cols * 4 + (ty == 19 ? (size_t)cols / 2 : 0);
        switch (ty) {
            case 16: nat2_gemv_kernel<16><<<g2, nth, sm, g_stream>>>(tab, which, rows, cols, x, x_stride, out, gc, uc); break;
            case 17: nat2_gemv_kernel<17><<<g2, nth, sm, g_stream>>>(tab, which, rows, cols, x, x_stride, out, gc, uc); break;
            case 22: nat2_gemv_kernel<22><<<g2, nth, sm, g_stream>>>(tab, which, rows, cols, x, x_stride, out, gc, uc); break;
            case 19: nat2_gemv_kernel<19><<<g2, nth, sm, g_stream>>>(tab, which, rows, cols, x, x_stride, out, gc, uc); break;
            case 42: nat2_gemv_kernel<42><<<g2, nth, sm, g_stream>>>(tab, which, rows, cols, x, x_stride, out, gc, uc); break;
            default: nat2_gemv_kernel<40><<<g2, nth, sm, g_stream>>>(tab, which, rows, cols, x, x_stride, out, gc, uc); break;
        }
        return 0;
    }
    dim3 g((rows + LT_GEMV_RPB - 1) / LT_GEMV_RPB, n);
    NAT_DISPATCH(ty, nat_gemv_kernel, g, 256, tab, which, rows, cols, x, x_stride, out);
    return 0;
}
// === NATIVE EXPERTS (end of the decode kernels) ===

static WgLoopExpert *d_loop_tab = NULL;
static int d_loop_tabcap = 0;
static float *d_loop_gu = NULL, *d_loop_act = NULL, *d_loop_y = NULL;
static size_t d_loop_cap = 0;

extern "C" {

int wg_loop_moe(int fmt, const WgLoopExpert *tab_host, int n, int d, int inter, float gc, float uc,
               const float *x_host, float *out_host) {
    if (n <= 0 || d <= 0 || inter <= 0) return -1;
    if (wg_begin(d, d, x_host) != 0) return -1;
    if (d_loop_tabcap < n) {
        if (d_loop_tab) cudaFree(d_loop_tab);
        if (cudaMalloc((void **)&d_loop_tab, (size_t)n * sizeof(WgLoopExpert)) != cudaSuccess) {
            d_loop_tab = NULL;
            d_loop_tabcap = 0;
            return -1;
        }
        d_loop_tabcap = n;
    }
    size_t need = (size_t)n * (size_t)(2 * inter > d ? 2 * inter : d);
    if (d_loop_cap < need) {
        cudaFree(d_loop_gu);
        cudaFree(d_loop_act);
        cudaFree(d_loop_y);
        d_loop_gu = d_loop_act = d_loop_y = NULL;
        d_loop_cap = 0;
        if (cudaMalloc((void **)&d_loop_gu, need * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&d_loop_act, need * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&d_loop_y, need * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        d_loop_cap = need;
    }
    if (cudaMemcpyAsync(d_loop_tab, tab_host, (size_t)n * sizeof(WgLoopExpert), cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess)
        return -1;
    int rows13 = 2 * inter;
    dim3 g1((rows13 + LT_GEMV_RPB - 1) / LT_GEMV_RPB, n);
    const int nat = fmt & 0x10000;
    if (nat) {
        if (nat_gemv((fmt >> 8) & 255, n, d_loop_tab, 0, rows13, d, g_x, 0, d_loop_gu)) return -1;
    } else {
        loop_gemv_kernel<<<g1, 256, 0, g_stream>>>(fmt, d_loop_tab, 0, rows13, d, g_x, 0, d_loop_gu);
    }
    const bool fuse = nat && nat2_eligible(fmt & 255, inter, 2 * inter) && gc > 0.0f && uc > 0.0f;
    if (!fuse)
        loop_act_kernel<<<(n * inter + 255) / 256, 256, 0, g_stream>>>(d_loop_tab, n, inter, d_loop_gu, gc, uc,
                                                                      d_loop_act);
    dim3 g2((d + LT_GEMV_RPB - 1) / LT_GEMV_RPB, n);
    if (nat) {
        if (fuse ? nat_gemv(fmt & 255, n, d_loop_tab, 1, d, inter, d_loop_gu, 2 * inter, d_loop_y, gc, uc)
                 : nat_gemv(fmt & 255, n, d_loop_tab, 1, d, inter, d_loop_act, inter, d_loop_y))
            return -1;
    } else {
        loop_gemv_kernel<<<g2, 256, 0, g_stream>>>(fmt, d_loop_tab, 1, d, inter, d_loop_act, inter, d_loop_y);
    }
    loop_sum_kernel<<<(d + 255) / 256, 256, 0, g_stream>>>(n, d, d_loop_y, g_out);
    if (cudaGetLastError() != cudaSuccess) return -1;
    return wg_finish((size_t)d, out_host);
}

}  // extern "C"

// --- Inkling 2 experts, many rows: grouped by expert, tiled over tokens -------
//
// Prefill routes every row of a chunk; the rows that picked an expert form its
// group, and one launch covers every resident group. A warp owns one weight
// row and walks its group's rows eight at a time, decoding each weight block
// once per eight tokens. Assignment-major buffers: `gu[a * 2I + r]`,
// `act[a * I + j]`, `y[a * d + r]`; the combine sums each row's assignments in
// router order, so the result does not depend on scheduling.

extern "C" {
typedef struct {
    const uint8_t *p13, *s13, *p2, *s2;
    float o13, o2;
    int a0, cnt;  // this expert's assignments: a0 .. a0 + cnt
} WgLoopGroup;
}

#define LT_TT 8

__global__ void loop_gemm_kernel(int fmt, const WgLoopGroup *groups, int which, int rows, int cols,
                                const float *x, const int *x_index, float *out) {
    const WgLoopGroup gr = groups[blockIdx.y];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const uint8_t *p = which ? gr.p2 : gr.p13;
    const uint8_t *s = which ? gr.s2 : gr.s13;
    float outer = fmt == 0 ? (which ? gr.o2 : gr.o13) : 1.0f;
    int blk = fmt == 0 ? 16 : 32;
    int nb = cols / blk;
    const size_t prow = fmt == 0 ? (size_t)cols / 2 : fmt == 2 ? (size_t)cols * 3 / 8 : (size_t)cols;
    const uint8_t *pr = p + (size_t)r * prow;
    const uint8_t *sr = s + (size_t)r * (fmt == 2 ? nb * 2 : nb);
    for (int t0 = 0; t0 < gr.cnt; t0 += LT_TT) {
        int tn = gr.cnt - t0 < LT_TT ? gr.cnt - t0 : LT_TT;
        const float *xs[LT_TT];
#pragma unroll
        for (int j = 0; j < LT_TT; j++) {
            int a = gr.a0 + t0 + (j < tn ? j : 0);
            int row = x_index ? x_index[a] : a;
            xs[j] = x + (size_t)row * cols;
        }
        float acc[LT_TT];
#pragma unroll
        for (int j = 0; j < LT_TT; j++) acc[j] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            float w[32];
            if (fmt == 0) {
                uint2 q = *reinterpret_cast<const uint2 *>(pr + b * 8);
                float sc = loop_e4m3(sr[b]);
#pragma unroll
                for (int k = 0; k < 16; k++) {
                    uint32_t word = k < 8 ? q.x : q.y;
                    w[k] = c_loop_fp4[(word >> (4 * (k & 7))) & 15u] * sc;
                }
            } else if (fmt == 2) {
                const uint32_t *q3 = reinterpret_cast<const uint32_t *>(pr + b * 12);
                const uint32_t qa = q3[0], qb = q3[1], qc = q3[2];
                const uint64_t w01 = (uint64_t)qa | ((uint64_t)qb << 32);
                const uint64_t w12 = (uint64_t)qb | ((uint64_t)qc << 32);
                float sc = __half2float(*reinterpret_cast<const __half *>(sr + b * 2));
#pragma unroll
                for (int k = 0; k < 32; k++) {
                    const int bit = 3 * k, kw = bit >> 5, sh = bit & 31;
                    const uint64_t v = kw == 0 ? w01 : kw == 1 ? w12 : (uint64_t)qc;
                    w[k] = ((float)(int)((v >> sh) & 7u) - 4.0f) * sc;
                }
            } else {
                const uint4 *q4 = reinterpret_cast<const uint4 *>(pr + b * 32);
                float sc = exp2f((float)sr[b] - 127.0f);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint4 q = q4[h];
                    uint32_t wv[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int k = 0; k < 16; k++) w[h * 16 + k] = loop_e4m3((wv[k >> 2] >> (8 * (k & 3))) & 255u) * sc;
                }
            }
            for (int j = 0; j < tn; j++) {
                const float *xb = xs[j] + b * blk;
                float sum = 0.0f;
                if (fmt == 0) {
#pragma unroll
                    for (int k = 0; k < 16; k++) sum += w[k] * xb[k];
                } else {
#pragma unroll
                    for (int k = 0; k < 32; k++) sum += w[k] * xb[k];
                }
                acc[j] += sum;
            }
        }
        for (int j = 0; j < LT_TT; j++) {
            float v = wg_warp_reduce(acc[j]);
            if (lane == 0 && j < tn) out[(size_t)(gr.a0 + t0 + j) * rows + r] = v * outer;
        }
    }
}

__global__ void loop_act_rows_kernel(int total, int inter, const float *gu, const float *wts, float gc, float uc,
                                    float *act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total * inter) return;
    int a = i / inter, j = i % inter;
    float g = gu[(size_t)a * 2 * inter + 2 * j], u = gu[(size_t)a * 2 * inter + 2 * j + 1];
    float sg = 1.0f / (1.0f + expf(-g));
    act[i] = gc * tanhf(g / gc) * sg * (uc * tanhf(u / uc)) * wts[a];
}

__global__ void loop_combine_kernel(int n, int k, int d, const int *asg, const float *y, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int r = i / d, c = i % d;
    float s = 0.0f;
    for (int j = 0; j < k; j++) s += y[(size_t)asg[r * k + j] * d + c];
    out[i] = s;
}


// --- Inkling 2 experts on the tensor cores (prefill) ---------------------------
//
// The grouped expert GEMM of `loop_gemm_kernel`, on `mma.sync.m16n8k16` (fp16 in,
// f32 accumulate). A block of four warps covers 64 weight rows x 32 of the
// group's tokens and steps k by 16:
//
// * Weights enter fp16 *exactly*: an E2M1 value is one of +-{0,.5,1,1.5,2,3,4,6},
//   an E4M3 value has three mantissa bits and |x| <= 448, and an int3 code is
//   one of the integers -4..3 — all representable. The per-block scales (E4M3
//   per 16 for NVFP4, 2^(e-127) per 32 for MXFP8, f16 per 32 for int3)
//   are not folded in: each k16 step's partial products are scaled in f32 by
//   their row's block scale before they join the accumulator (an MXFP8 or int3
//   block spans two steps with the same scale), and the NVFP4 outer scale is
//   applied at the end. So the weights are used as stored.
// * Activations are rounded to fp16 once (<= 2^-11 relative). The MoE inputs are
//   RMS-normalised rows and the capped activation is bounded by
//   gate_cap * up_cap * route_scale, far inside fp16's range.
//
// Fragment layout (PTX m16n8k16, g = lane / 4, t = lane % 4):
//   A (16 x 16 weights, row-major): a0 = (g, 2t..2t+1), a1 = (g+8, 2t..), a2 = (g, 2t+8..), a3 = (g+8, 2t+8..)
//   B (16 x 8 activations, k-major per token): b0 = (k 2t..2t+1, token g), b1 = (k 2t+8.., token g)
//   C (16 x 8): c0 = (g, 2t), c1 = (g, 2t+1), c2 = (g+8, 2t), c3 = (g+8, 2t+1)

#define LT_TC_BM 64
#define LT_TC_BN 32
#define LT_TC_LD 24  // halves per smem row (16 + 8): keeps fragment loads off one bank

__global__ void loop_tc_kernel(int fmt, const WgLoopGroup *groups, int which, int rows, int cols, const float *x,
                              const int *x_index, float *out) {
    __shared__ __half sA[LT_TC_BM][LT_TC_LD];
    __shared__ __half sB[LT_TC_BN][LT_TC_LD];
    __shared__ float sS[LT_TC_BM];
    const WgLoopGroup gr = groups[blockIdx.y];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r0 = blockIdx.x * LT_TC_BM;
    const uint8_t *p = which ? gr.p2 : gr.p13;
    const uint8_t *s = which ? gr.s2 : gr.s13;
    const float outer = fmt == 0 ? (which ? gr.o2 : gr.o13) : 1.0f;
    const int blk = fmt == 0 ? 16 : 32;
    const int nb = cols / blk;
    const size_t prow = fmt == 0 ? (size_t)cols / 2 : fmt == 2 ? (size_t)cols * 3 / 8 : (size_t)cols;
    for (int t0 = 0; t0 < gr.cnt; t0 += LT_TC_BN) {
        const int tn = gr.cnt - t0 < LT_TC_BN ? gr.cnt - t0 : LT_TC_BN;
        float acc[4][4];
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) acc[a][b] = 0.0f;
        for (int k0 = 0; k0 < cols; k0 += 16) {
            // Weights: thread -> (row tid/2, eight values of this k16 step).
            {
                const int rr = tid >> 1, half = tid & 1, r = r0 + rr;
                __half v[8];
                if (r < rows) {
                    if (fmt == 0) {
                        uint32_t w = *reinterpret_cast<const uint32_t *>(p + (size_t)r * prow + k0 / 2 + half * 4);
#pragma unroll
                        for (int j = 0; j < 8; j++) v[j] = __float2half(c_loop_fp4[(w >> (4 * j)) & 15u]);
                    } else if (fmt == 2) {
                        // 32 values in three words; this thread's eight all fall
                        // inside one block (k0 steps by 16, half by 8).
                        const uint32_t *q3 = reinterpret_cast<const uint32_t *>(p + (size_t)r * prow + (size_t)(k0 >> 5) * 12);
                        const int bit = 3 * ((k0 & 31) + half * 8), wi = bit >> 5, sh = bit & 31;
                        const uint64_t wv = (uint64_t)q3[wi] | (wi < 2 ? ((uint64_t)q3[wi + 1] << 32) : 0ull);
#pragma unroll
                        for (int j = 0; j < 8; j++) v[j] = __float2half((float)(int)((wv >> (sh + 3 * j)) & 7u) - 4.0f);
                    } else {
                        uint2 w = *reinterpret_cast<const uint2 *>(p + (size_t)r * prow + k0 + half * 8);
#pragma unroll
                        for (int j = 0; j < 8; j++) v[j] = __float2half(loop_e4m3(((j < 4 ? w.x : w.y) >> (8 * (j & 3))) & 255u));
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) v[j] = __float2half(0.0f);
                }
#pragma unroll
                for (int j = 0; j < 8; j++) sA[rr][half * 8 + j] = v[j];
                if (tid < LT_TC_BM) {
                    const int rs = r0 + tid;
                    float sc = 0.0f;
                    if (rs < rows) {
                        if (fmt == 2) {
                            sc = __half2float(*reinterpret_cast<const __half *>(s + ((size_t)rs * nb + k0 / blk) * 2));
                        } else {
                            uint8_t b = s[(size_t)rs * nb + k0 / blk];
                            sc = fmt == 0 ? loop_e4m3(b) : exp2f((float)b - 127.0f);
                        }
                    }
                    sS[tid] = sc;
                }
            }
            // Activations: thread -> (token tid/4, four values).
            {
                const int tk = tid >> 2, q = (tid & 3) * 4;
                float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (tk < tn) {
                    const int a = gr.a0 + t0 + tk;
                    const int row = x_index ? x_index[a] : a;
                    const float *xr = x + (size_t)row * cols + k0 + q;
#pragma unroll
                    for (int j = 0; j < 4; j++) xv[j] = xr[j];
                }
#pragma unroll
                for (int j = 0; j < 4; j++) sB[tk][q + j] = __float2half(xv[j]);
            }
            __syncthreads();
            // Warp `warp` owns rows warp*16 .. +16; four n-tiles of 8 tokens.
            const int wr = warp * 16;
            uint32_t af[4];
            af[0] = *reinterpret_cast<const uint32_t *>(&sA[wr + g][2 * t4]);
            af[1] = *reinterpret_cast<const uint32_t *>(&sA[wr + g + 8][2 * t4]);
            af[2] = *reinterpret_cast<const uint32_t *>(&sA[wr + g][2 * t4 + 8]);
            af[3] = *reinterpret_cast<const uint32_t *>(&sA[wr + g + 8][2 * t4 + 8]);
            const float sc_lo = sS[wr + g], sc_hi = sS[wr + g + 8];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                uint32_t bf[2];
                bf[0] = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + g][2 * t4]);
                bf[1] = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + g][2 * t4 + 8]);
                float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                wg_mma16816(tmp, af, bf);
                acc[nt][0] += tmp[0] * sc_lo;
                acc[nt][1] += tmp[1] * sc_lo;
                acc[nt][2] += tmp[2] * sc_hi;
                acc[nt][3] += tmp[3] * sc_hi;
            }
            __syncthreads();
        }
        const int wr = warp * 16;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = r0 + wr + g + (e >= 2 ? 8 : 0);
                const int tk = nt * 8 + 2 * t4 + (e & 1);
                if (r < rows && tk < tn) out[(size_t)(gr.a0 + t0 + tk) * rows + r] = acc[nt][e] * outer;
            }
        }
    }
}

// === NATIVE EXPERTS (begin): the grouped GEMM on the tensor cores ===
//
// `loop_tc_kernel` with the weights taken from native blocks: a thread's eight
// values of a k16 step are exactly one `nat_dec8` group. They enter fp16 with their
// block scales already applied (relative error 2^-11, the same as the
// activations'), so the per-row scale column is 1.
template <int TY>
__global__ void nat_tc_kernel(const WgLoopGroup *groups, int which, int rows, int cols, const float *x,
                             const int *x_index, float *out) {
    __shared__ __half sA[LT_TC_BM][LT_TC_LD];
    __shared__ __half sB[LT_TC_BN][LT_TC_LD];
    __shared__ uint64_t sg[NAT_NG(TY)];
    __shared__ uint32_t sg3[NAT_NG3(TY)];
    __shared__ uint8_t ss[128];
    nat_load_tabs<TY>(sg, sg3, ss);
    __syncthreads();
    const WgLoopGroup gr = groups[blockIdx.y];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r0 = blockIdx.x * LT_TC_BM;
    const uint8_t *p = which ? gr.p2 : gr.p13;
    const float outer = which ? gr.o2 : gr.o13;
    const size_t rb = (size_t)(cols / NAT_BE(TY)) * NAT_BB(TY);
    for (int t0 = 0; t0 < gr.cnt; t0 += LT_TC_BN) {
        const int tn = gr.cnt - t0 < LT_TC_BN ? gr.cnt - t0 : LT_TC_BN;
        float acc[4][4];
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) acc[a][b] = 0.0f;
        for (int k0 = 0; k0 < cols; k0 += 16) {
            {
                const int rr = tid >> 1, half = tid & 1, r = r0 + rr;
                float w[8];
                if (r < rows) {
                    nat_dec8<TY>(p + (size_t)r * rb, (k0 >> 3) + half, sg, sg3, ss, w);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) w[j] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < 8; j++) sA[rr][half * 8 + j] = __float2half(w[j]);
            }
            {
                const int tk = tid >> 2, q = (tid & 3) * 4;
                float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (tk < tn) {
                    const int a = gr.a0 + t0 + tk;
                    const int row = x_index ? x_index[a] : a;
                    const float *xr = x + (size_t)row * cols + k0 + q;
#pragma unroll
                    for (int j = 0; j < 4; j++) xv[j] = xr[j];
                }
#pragma unroll
                for (int j = 0; j < 4; j++) sB[tk][q + j] = __float2half(xv[j]);
            }
            __syncthreads();
            const int wr = warp * 16;
            uint32_t af[4];
            af[0] = *reinterpret_cast<const uint32_t *>(&sA[wr + g][2 * t4]);
            af[1] = *reinterpret_cast<const uint32_t *>(&sA[wr + g + 8][2 * t4]);
            af[2] = *reinterpret_cast<const uint32_t *>(&sA[wr + g][2 * t4 + 8]);
            af[3] = *reinterpret_cast<const uint32_t *>(&sA[wr + g + 8][2 * t4 + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                uint32_t bf[2];
                bf[0] = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + g][2 * t4]);
                bf[1] = *reinterpret_cast<const uint32_t *>(&sB[nt * 8 + g][2 * t4 + 8]);
                wg_mma16816(acc[nt], af, bf);
            }
            __syncthreads();
        }
        const int wr = warp * 16;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = r0 + wr + g + (e >= 2 ? 8 : 0);
                const int tk = nt * 8 + 2 * t4 + (e & 1);
                if (r < rows && tk < tn) out[(size_t)(gr.a0 + t0 + tk) * rows + r] = acc[nt][e] * outer;
            }
        }
    }
}

static int nat_tc(int ty, int g, int which, int rows, int cols, const WgLoopGroup *groups, const float *x,
                  const int *x_index, float *out) {
    dim3 grid((rows + LT_TC_BM - 1) / LT_TC_BM, g);
    NAT_DISPATCH(ty, nat_tc_kernel, grid, 128, groups, which, rows, cols, x, x_index, out);
    return 0;
}
// === NATIVE EXPERTS (end) ===

// === NATIVE EXPERTS TC2 (begin): the grouped GEMM with fp16 activations and 64-token tiles ===
//
// `nat_tc_kernel` re-decoded a weight tile for every 32 tokens and staged the
// activations a float at a time with a barrier every k16. This one decodes a 64 x 64
// slab of weights once for 64 tokens, takes the activations as fp16 rows (converted
// once per call: `loop_x2h_kernel`, and the activation kernel writes fp16 directly)
// in 16-byte loads, and runs four k16 steps between barriers. The fp16 values and the
// k order of the accumulation are the old kernel's, so the result is bit-identical.
#define NT2_BM 64
#define NT2_BN 64
#define NT2_BK 64
#define NT2_LD 72  // halves per smem row (64 + 8): fragment loads stay off one bank

__global__ void loop_x2h_kernel(const float *x, __half *xh, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xh[i] = __float2half(x[i]);
}

__global__ void loop_act_rows_h_kernel(int total, int inter, const float *gu, const float *wts, float gc, float uc,
                                      __half *act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total * inter) return;
    int a = i / inter, j = i % inter;
    float g = gu[(size_t)a * 2 * inter + 2 * j], u = gu[(size_t)a * 2 * inter + 2 * j + 1];
    float sg = 1.0f / (1.0f + expf(-g));
    act[i] = __float2half(gc * tanhf(g / gc) * sg * (uc * tanhf(u / uc)) * wts[a]);
}

template <int TY>
__global__ __launch_bounds__(256) void nat_tc2_kernel(const WgLoopGroup *groups, int which, int rows, int cols,
                                                     const __half *x, const int *x_index, float *out) {
    __shared__ __align__(16) __half sA[NT2_BM][NT2_LD];
    __shared__ __align__(16) __half sB[NT2_BN][NT2_LD];
    __shared__ uint64_t sg[NAT_NG(TY)];
    __shared__ uint32_t sg3[NAT_NG3(TY)];
    __shared__ uint8_t ss[128];
    nat_load_tabs<TY>(sg, sg3, ss);
    __syncthreads();
    const WgLoopGroup gr = groups[blockIdx.y];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int wrow = (warp & 3) * 16, wtok = (warp >> 2) * 32;
    const int r0 = blockIdx.x * NT2_BM;
    const uint8_t *p = which ? gr.p2 : gr.p13;
    const float outer = which ? gr.o2 : gr.o13;
    const size_t rb = (size_t)(cols / NAT_BE(TY)) * NAT_BB(TY);
    const int arow = tid >> 2, ar = r0 + arow;
    for (int t0 = 0; t0 < gr.cnt; t0 += NT2_BN) {
        const int tn = gr.cnt - t0 < NT2_BN ? gr.cnt - t0 : NT2_BN;
        float acc[4][4];
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) acc[a][b] = 0.0f;
        for (int k0 = 0; k0 < cols; k0 += NT2_BK) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int h = (tid & 3) + 4 * i;
                float w[8];
                if (ar < rows) {
                    nat_dec8<TY>(p + (size_t)ar * rb, (k0 >> 3) + h, sg, sg3, ss, w);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) w[j] = 0.0f;
                }
                __half2 h2[4];
#pragma unroll
                for (int j = 0; j < 4; j++) h2[j] = __floats2half2_rn(w[2 * j], w[2 * j + 1]);
                *reinterpret_cast<uint4 *>(&sA[arow][h * 8]) = *reinterpret_cast<const uint4 *>(h2);
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + 256 * i, tk = idx >> 3, c8 = idx & 7;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tk < tn) {
                    const int a = gr.a0 + t0 + tk;
                    const int row = x_index ? x_index[a] : a;
                    v = *reinterpret_cast<const uint4 *>(x + (size_t)row * cols + k0 + c8 * 8);
                }
                *reinterpret_cast<uint4 *>(&sB[tk][c8 * 8]) = v;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < NT2_BK; kk += 16) {
                uint32_t af[4];
                af[0] = *reinterpret_cast<const uint32_t *>(&sA[wrow + g][kk + 2 * t4]);
                af[1] = *reinterpret_cast<const uint32_t *>(&sA[wrow + g + 8][kk + 2 * t4]);
                af[2] = *reinterpret_cast<const uint32_t *>(&sA[wrow + g][kk + 2 * t4 + 8]);
                af[3] = *reinterpret_cast<const uint32_t *>(&sA[wrow + g + 8][kk + 2 * t4 + 8]);
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    uint32_t bf[2];
                    bf[0] = *reinterpret_cast<const uint32_t *>(&sB[wtok + nt * 8 + g][kk + 2 * t4]);
                    bf[1] = *reinterpret_cast<const uint32_t *>(&sB[wtok + nt * 8 + g][kk + 2 * t4 + 8]);
                    wg_mma16816(acc[nt], af, bf);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = r0 + wrow + g + (e >= 2 ? 8 : 0);
                const int tk = wtok + nt * 8 + 2 * t4 + (e & 1);
                if (r < rows && tk < tn) out[(size_t)(gr.a0 + t0 + tk) * rows + r] = acc[nt][e] * outer;
            }
        }
    }
}

#define NAT_DISPATCH_H(ty, K, grid, blk, ...)                                       \
    switch (ty) {                                                                   \
        case 16: K<16><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 17: K<17><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 18: K<18><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 19: K<19><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 21: K<21><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 22: K<22><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 40: K<40><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 42: K<42><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;             \
        case 2: K<2><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;                \
        case 6: K<6><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;                \
        case 8: K<8><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;                \
        case 12: K<12><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;              \
        case 13: K<13><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;              \
        case 14: K<14><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;              \
        case 20: K<20><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;              \
        case 23: K<23><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;              \
        case 11: K<11><<<grid, blk, 0, g_stream>>>(__VA_ARGS__); break;              \
        default: return -1;                                                         \
    }

static int nat_tc2(int ty, int g, int which, int rows, int cols, const WgLoopGroup *groups, const __half *x,
                   const int *x_index, float *out) {
    if (cols % NT2_BK != 0) return -1;
    dim3 grid((rows + NT2_BM - 1) / NT2_BM, g);
    NAT_DISPATCH_H(ty, nat_tc2_kernel, grid, 256, groups, which, rows, cols, x, x_index, out);
    return 0;
}

static int g_nat_tc2 = -1;
static int nat2_on(void) {
    if (g_nat_tc2 < 0) {
        const char *e = getenv("WEAVER_LOOP_NAT_TC2");
        g_nat_tc2 = !(e && e[0] == '0');
    }
    return g_nat_tc2;
}
static int g_loop_nrows = 0;
static __half *d_loop_xh = NULL, *d_loop_acth = NULL;
static size_t c_loop_xh = 0, c_loop_acth = 0;
extern "C" void wg_loop_set_nat2(int on) { g_nat_tc2 = on; }
// === NATIVE EXPERTS TC2 (end) ===

static int g_loop_tc = 1;

extern "C" {
// 1: grouped expert GEMMs on the tensor cores (default); 0: the scalar kernel.
void wg_loop_set_tc(int on) { g_loop_tc = on; }
}

static WgLoopGroup *d_loop_groups = NULL;
static int d_loop_groupcap = 0;
static int *d_loop_idx = NULL, *d_loop_asg = NULL;
static float *d_loop_wts = NULL, *d_loop_rgu = NULL, *d_loop_ract = NULL, *d_loop_ry = NULL;
static size_t c_loop_idx = 0, c_loop_asg = 0, c_loop_wts = 0, c_loop_gu = 0, c_loop_act = 0, c_loop_y = 0;
static int g_loop_total = 0;

static int loop_grow(void **p, size_t *cap, size_t need) {
    if (*cap >= need) return 0;
    if (*p) cudaFree(*p);
    *p = NULL;
    *cap = 0;
    if (cudaMalloc(p, need) != cudaSuccess) {
        cudaGetLastError();
        *p = NULL;
        return -1;
    }
    *cap = need;
    return 0;
}

extern "C" {

// Stage a chunk's rows (n x d), each assignment's source row and routing
// weight, and each row's assignments in router order (n x k).
int wg_loop_rows_begin(const float *x_host, int n, int d, int inter, int k, const int *x_index, const float *wts,
                      const int *asg) {
    size_t total = (size_t)n * k;
    g_loop_nrows = n;
    if (wg_reserve((size_t)n * d, (size_t)n * d) != 0) return -1;
    memcpy(h_x, x_host, (size_t)n * d * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, (size_t)n * d * sizeof(float), cudaMemcpyHostToDevice, g_stream) != cudaSuccess)
        return -1;
    if (loop_grow((void **)&d_loop_idx, &c_loop_idx, total * sizeof(int)) ||
        loop_grow((void **)&d_loop_asg, &c_loop_asg, total * sizeof(int)) ||
        loop_grow((void **)&d_loop_wts, &c_loop_wts, total * sizeof(float)) ||
        loop_grow((void **)&d_loop_rgu, &c_loop_gu, total * 2 * inter * sizeof(float)) ||
        loop_grow((void **)&d_loop_ract, &c_loop_act, total * inter * sizeof(float)) ||
        loop_grow((void **)&d_loop_ry, &c_loop_y, total * d * sizeof(float)))
        return -1;
    if (cudaMemcpyAsync(d_loop_idx, x_index, total * sizeof(int), cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_loop_asg, asg, total * sizeof(int), cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_loop_wts, wts, total * sizeof(float), cudaMemcpyHostToDevice, g_stream) != cudaSuccess)
        return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    g_loop_total = (int)total;
    return 0;
}

// Run `g` expert groups, all resident. Synchronises before returning, so the
// caller may then refill any slot these groups read.
int wg_loop_rows_groups(int fmt, const WgLoopGroup *groups, int g, int d, int inter, float gc, float uc) {
    if (g <= 0) return 0;
    if (d_loop_groupcap < g) {
        if (d_loop_groups) cudaFree(d_loop_groups);
        if (cudaMalloc((void **)&d_loop_groups, (size_t)g * sizeof(WgLoopGroup)) != cudaSuccess) {
            cudaGetLastError();
            d_loop_groups = NULL;
            d_loop_groupcap = 0;
            return -1;
        }
        d_loop_groupcap = g;
    }
    if (cudaMemcpyAsync(d_loop_groups, groups, (size_t)g * sizeof(WgLoopGroup), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess)
        return -1;
    int rows13 = 2 * inter;
    const int tc = g_loop_tc;
    const int nat = fmt & 0x10000;
    const int nat2 = nat && nat2_on() && d % NT2_BK == 0 && inter % NT2_BK == 0;
    if (nat2) {
        const size_t nx = (size_t)g_loop_nrows * d;
        if (loop_grow((void **)&d_loop_xh, &c_loop_xh, nx * sizeof(__half))) return -1;
        loop_x2h_kernel<<<(unsigned)((nx + 255) / 256), 256, 0, g_stream>>>(g_x, d_loop_xh, nx);
        if (nat_tc2((fmt >> 8) & 255, g, 0, rows13, d, d_loop_groups, d_loop_xh, d_loop_idx, d_loop_rgu)) return -1;
    } else if (nat) {
        if (nat_tc((fmt >> 8) & 255, g, 0, rows13, d, d_loop_groups, g_x, d_loop_idx, d_loop_rgu)) return -1;
    } else if (tc) {
        dim3 t1((rows13 + LT_TC_BM - 1) / LT_TC_BM, g);
        loop_tc_kernel<<<t1, 128, 0, g_stream>>>(fmt, d_loop_groups, 0, rows13, d, g_x, d_loop_idx, d_loop_rgu);
    } else {
        dim3 g1((rows13 + 7) / 8, g);
        loop_gemm_kernel<<<g1, 256, 0, g_stream>>>(fmt, d_loop_groups, 0, rows13, d, g_x, d_loop_idx, d_loop_rgu);
    }
    int total = g_loop_total;
    if (nat2) {
        if (loop_grow((void **)&d_loop_acth, &c_loop_acth, (size_t)total * inter * sizeof(__half))) return -1;
        loop_act_rows_h_kernel<<<(total * inter + 255) / 256, 256, 0, g_stream>>>(total, inter, d_loop_rgu, d_loop_wts,
                                                                                 gc, uc, d_loop_acth);
        if (nat_tc2(fmt & 255, g, 1, d, inter, d_loop_groups, d_loop_acth, NULL, d_loop_ry)) return -1;
    } else {
    loop_act_rows_kernel<<<(total * inter + 255) / 256, 256, 0, g_stream>>>(total, inter, d_loop_rgu, d_loop_wts, gc,
                                                                           uc, d_loop_ract);
    if (nat) {
        if (nat_tc(fmt & 255, g, 1, d, inter, d_loop_groups, d_loop_ract, NULL, d_loop_ry)) return -1;
    } else if (tc) {
        dim3 t2((d + LT_TC_BM - 1) / LT_TC_BM, g);
        loop_tc_kernel<<<t2, 128, 0, g_stream>>>(fmt, d_loop_groups, 1, d, inter, d_loop_ract, NULL, d_loop_ry);
    } else {
        dim3 g2((d + 7) / 8, g);
        loop_gemm_kernel<<<g2, 256, 0, g_stream>>>(fmt, d_loop_groups, 1, d, inter, d_loop_ract, NULL, d_loop_ry);
    }
    }
    if (cudaGetLastError() != cudaSuccess) return -1;
    return (int)cudaStreamSynchronize(g_stream);
}

int wg_loop_rows_end(int n, int k, int d, float *out_host) {
    loop_combine_kernel<<<(n * d + 255) / 256, 256, 0, g_stream>>>(n, k, d, d_loop_asg, d_loop_ry, g_out);
    if (cudaGetLastError() != cudaSuccess) return -1;
    return wg_finish((size_t)n * d, out_host);
}

}  // extern "C"

// --- Inkling 2 attention on the card -------------------------------------------
//
// K and V live in VRAM as f16, `cap` rows per layer application, row of
// absolute position p at `p % cap` (a ring on window layers). One warp per
// (query row, head): the relative-bias profile for the distances it can see is
// built in shared memory first, then an online softmax runs over the keys with
// the per-head sink as an extra logit whose value is zero. head_dim is 128:
// each lane holds four dimensions.

#define LT_AW 8          // warps per block

// Every lane gets the sum (`wg_warp_reduce` leaves it in lane 0 only).
__device__ __forceinline__ float loop_warp_allsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
#define LT_PROF 1024     // max relative extent kept in shared memory

// --- Inkling 2 KV at 4 bits ----------------------------------------------------
// Each 32-dim block of a KV row is 16 packed bytes plus an f16 scale, with
// `value = (q - 8) * d` and `d = max|v| / 7`: 18 bytes a block, 576 bytes a row
// for eight KV heads of 128 (2048 as f16). The kernels stage a packed tile into
// the same shared-memory halves they always used, so only the loads changed.
// The host path is untouched; only the device ring is packed.
#define LT_Q4B 18
// A head's four blocks sit as a 72-byte segment: 4 x 16 nibble bytes, then the 4 f16
// scales, so a lane's 8 data bytes are one aligned 64-bit load (the 18-byte interleave
// made every load 2-byte aligned, 3x the load instructions on the decode kernel).
// Block `b` of a row (head b / 4): data at `LT_Q4_DATA(b)`, scale at `LT_Q4_SCALE(b)`.
#define LT_Q4_DATA(b) ((((b) >> 2) * 72) + ((b) & 3) * 16)
#define LT_Q4_SCALE(b) ((((b) >> 2) * 72) + 64 + ((b) & 3) * 2)

__device__ __forceinline__ float loop_q4_scale(const unsigned char *row, int b) {
    return __half2float(*reinterpret_cast<const __half *>(row + LT_Q4_SCALE(b)));
}

// Four consecutive values starting at byte `j` of block `b` of the row.
__device__ __forceinline__ void loop_q4_quad(const unsigned char *row, int b, int j, float *o) {
    unsigned char b0 = row[LT_Q4_DATA(b) + j], b1 = row[LT_Q4_DATA(b) + j + 1];
    float d = loop_q4_scale(row, b);
    o[0] = ((b0 & 15) - 8) * d;
    o[1] = ((b0 >> 4) - 8) * d;
    o[2] = ((b1 & 15) - 8) * d;
    o[3] = ((b1 >> 4) - 8) * d;
}

// --- Inkling 2 KV at 8 bits (`q4 == 2` in the kernels below; `q4 == 1` is the 4-bit ring) ---------
// A head's 136-byte segment: 128 int8 values, then the 4 f16 scales of its 32-value blocks
// (`value = q * d`, `d = max|v| / 127`). 8-byte aligned, so a lane's loads are 64-bit.
#define LT_Q8H 136
#define LT_Q8_DATA(b) ((((b) >> 2) * 136) + ((b) & 3) * 32)
#define LT_Q8_SCALE(b) ((((b) >> 2) * 136) + 128 + ((b) & 3) * 2)
// Bytes of one KV row of `kvh` heads in ring mode `m` (1: 4-bit, 2: 8-bit).
#define LT_KVROW(m, kvh) ((kvh) * ((m) == 2 ? LT_Q8H : 72))

__device__ __forceinline__ float loop_q8_scale(const unsigned char *row, int b) {
    return __half2float(*reinterpret_cast<const __half *>(row + LT_Q8_SCALE(b)));
}

__global__ void loop_attn_kernel(const float *q, const float *r, const float *sink, const __half *kc, const __half *vc,
                                const float *table, int n, int h, int kvh, int dr, int ext, int window, int cap,
                                int pos0, int first_kept, float scale, float *ctx, int q4) {
    __shared__ float prof[LT_AW][LT_PROF];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int job = blockIdx.x * LT_AW + warp;
    if (job >= n * h) return;
    int t = job / h, hh = job % h, kh = hh / (h / kvh);
    int pos = pos0 + t;
    int lo = window > 0 ? pos + 1 - window : 0;
    if (lo < first_kept) lo = first_kept;
    if (lo < 0) lo = 0;
    const int hd = 128;
    const float *qh = q + ((size_t)t * h + hh) * hd;
    const float *rh = r + ((size_t)t * h + hh) * dr;
    int span = pos - lo + 1;
    int np = span < ext ? span : ext;
    if (np > LT_PROF) np = LT_PROF;
    for (int dd = lane; dd < np; dd += 32) {
        const float *tb = table + (size_t)dd * dr;
        float b = rh[0] * tb[0];
        for (int k = 1; k < dr; k++) b += rh[k] * tb[k];
        prof[warp][dd] = b;
    }
    __syncwarp();
    float q0 = qh[lane * 4], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];
    float m = sink[(size_t)t * h + hh];
    float l = 1.0f;  // the sink's own term, exp(sink - m) with m = sink
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    size_t kv = (size_t)kvh * hd;
    const int q4row = LT_KVROW(q4, kvh);
    const int q4b = kh * 4 + (lane >> 3);
    const int q4j = (lane & 7) * 2;
    for (int p = lo; p <= pos; p++) {
        float kf[4], vf[4];
        if (q4 == 2) {
            const unsigned char *kb = (const unsigned char *)kc + (size_t)(p % cap) * q4row;
            const unsigned char *vb = (const unsigned char *)vc + (size_t)(p % cap) * q4row;
            const unsigned kw = *reinterpret_cast<const unsigned *>(kb + LT_Q8_DATA(q4b) + (lane & 7) * 4);
            const unsigned vw = *reinterpret_cast<const unsigned *>(vb + LT_Q8_DATA(q4b) + (lane & 7) * 4);
            const float kd = loop_q8_scale(kb, q4b), vd = loop_q8_scale(vb, q4b);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                kf[j] = (float)((int)(kw << (24 - 8 * j)) >> 24) * kd;
                vf[j] = (float)((int)(vw << (24 - 8 * j)) >> 24) * vd;
            }
        } else if (q4) {
            size_t row = (size_t)(p % cap) * q4row;
            loop_q4_quad((const unsigned char *)kc + row, q4b, q4j, kf);
            loop_q4_quad((const unsigned char *)vc + row, q4b, q4j, vf);
        } else {
            size_t row = (size_t)(p % cap) * kv + (size_t)kh * hd + lane * 4;
            float2 ka = __half22float2(reinterpret_cast<const __half2 *>(kc + row)[0]);
            float2 kb = __half22float2(reinterpret_cast<const __half2 *>(kc + row)[1]);
            float2 va = __half22float2(reinterpret_cast<const __half2 *>(vc + row)[0]);
            float2 vb = __half22float2(reinterpret_cast<const __half2 *>(vc + row)[1]);
            kf[0] = ka.x; kf[1] = ka.y; kf[2] = kb.x; kf[3] = kb.y;
            vf[0] = va.x; vf[1] = va.y; vf[2] = vb.x; vf[3] = vb.y;
        }
        float s = q0 * kf[0] + q1 * kf[1] + q2 * kf[2] + q3 * kf[3];
        s = loop_warp_allsum(s) * scale;
        int dist = pos - p;
        if (dist < np) s += prof[warp][dist];
        float mn = fmaxf(m, s);
        float c = __expf(m - mn), w = __expf(s - mn);
        a0 = a0 * c + w * vf[0];
        a1 = a1 * c + w * vf[1];
        a2 = a2 * c + w * vf[2];
        a3 = a3 * c + w * vf[3];
        l = l * c + w;
        m = mn;
    }
    float inv = 1.0f / l;
    float *o = ctx + ((size_t)t * h + hh) * hd + lane * 4;
    o[0] = a0 * inv;
    o[1] = a1 * inv;
    o[2] = a2 * inv;
    o[3] = a3 * inv;
}


// --- Inkling 2 attention, key-tiled ---------------------------------------------
//
// One block per (16 query rows, KV head): the GQA heads sharing that KV head
// give 16 * group (row, head) pairs, spread over the block's eight warps. Keys
// stream through shared memory 32 at a time; within a tile, lane j scores key j
// against the pair's query (a whole 128-dim dot, no reduction per key), so the
// online softmax needs one warp max and one warp sum per tile instead of a
// reduction per key, and every pair reuses the same K/V tile. The relative bias
// is read from the table per (pair, key); the sink starts each pair's softmax
// as a zero-valued logit, as in `loop_attn_kernel`.

#define LT_T_QR 16       // query rows per block
#define LT_T_KT 32       // keys per tile
#define LT_T_KLD 130     // halves per K/V smem row: 65 words, so lane j's row is its own bank
#define LT_T_MAXP 48     // pairs per block (16 rows x group <= 3)

__global__ void loop_attn_tiled_kernel(const float *q, const float *r, const float *sink, const __half *kc,
                                      const __half *vc, const float *table, int n, int h, int kvh, int dr, int ext,
                                      int window, int cap, int pos0, int first_kept, float scale, float *ctx,
                                      int q4) {
    __shared__ __half sK[LT_T_KT][LT_T_KLD];
    __shared__ __half sV[LT_T_KT][LT_T_KLD];
    __shared__ float sQ[LT_T_MAXP][128];
    __shared__ float sR[LT_T_MAXP][16];
    const int grp = h / kvh;
    const int kh = blockIdx.y;
    const int t0 = blockIdx.x * LT_T_QR;
    const int rows = n - t0 < LT_T_QR ? n - t0 : LT_T_QR;
    const int np = rows * grp;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t kv = (size_t)kvh * 128;
    const int q4row = LT_KVROW(q4, kvh);
    // Stage the pairs' queries and relative vectors. Pair p = (row p / grp, head kh*grp + p % grp).
    for (int i = tid; i < np * 128; i += blockDim.x) {
        int p = i >> 7, dd = i & 127;
        int t = t0 + p / grp, hh = kh * grp + p % grp;
        sQ[p][dd] = q[((size_t)t * h + hh) * 128 + dd];
    }
    for (int i = tid; i < np * dr; i += blockDim.x) {
        int p = i / dr, k = i % dr;
        int t = t0 + p / grp, hh = kh * grp + p % grp;
        sR[p][k] = r[((size_t)t * h + hh) * dr + k];
    }
    // Keys the block needs: from the first row's window start to the last row's position.
    const int pos_first = pos0 + t0, pos_last = pos0 + t0 + rows - 1;
    int klo = window > 0 ? pos_first + 1 - window : 0;
    if (klo < first_kept) klo = first_kept;
    if (klo < 0) klo = 0;
    // Each warp owns pairs warp, warp + 8, ...: at most 6 (48 / 8).
    float m[6], l[6], a[6][4];
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int p = warp + 8 * j;
        m[j] = p < np ? sink[((size_t)(t0 + p / grp) * h + kh * grp + p % grp)] : 0.0f;
        l[j] = 1.0f;
        a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0.0f;
    }
    __syncthreads();
    for (int k0 = klo; k0 <= pos_last; k0 += LT_T_KT) {
        // Load the tile (keys k0 .. k0+31) as half2 pairs.
        for (int i = tid; i < LT_T_KT * 64; i += blockDim.x) {
            int kk = i >> 6, c2 = i & 63;
            int p = k0 + kk;
            __half2 kz = __float2half2_rn(0.0f), vz = kz;
            if (p <= pos_last) {
                if (q4 == 2) {
                    size_t row = (size_t)(p % cap) * q4row;
                    const int bb = kh * 4 + (c2 >> 4);
                    const signed char *kb = (const signed char *)kc + row, *vb = (const signed char *)vc + row;
                    const int o = LT_Q8_DATA(bb) + 2 * (c2 & 15);
                    const float kd = loop_q8_scale((const unsigned char *)kb, bb), vd = loop_q8_scale((const unsigned char *)vb, bb);
                    kz = __floats2half2_rn(kb[o] * kd, kb[o + 1] * kd);
                    vz = __floats2half2_rn(vb[o] * vd, vb[o + 1] * vd);
                } else if (q4) {
                    size_t row = (size_t)(p % cap) * q4row;
                    const int bb = kh * 4 + (c2 >> 4);
                    const unsigned char *kb = (const unsigned char *)kc + row, *vb = (const unsigned char *)vc + row;
                    unsigned char kx = kb[LT_Q4_DATA(bb) + (c2 & 15)], vx = vb[LT_Q4_DATA(bb) + (c2 & 15)];
                    float kd = loop_q4_scale(kb, bb), vd = loop_q4_scale(vb, bb);
                    kz = __floats2half2_rn(((kx & 15) - 8) * kd, ((kx >> 4) - 8) * kd);
                    vz = __floats2half2_rn(((vx & 15) - 8) * vd, ((vx >> 4) - 8) * vd);
                } else {
                    size_t row = (size_t)(p % cap) * kv + (size_t)kh * 128 + 2 * c2;
                    kz = *reinterpret_cast<const __half2 *>(kc + row);
                    vz = *reinterpret_cast<const __half2 *>(vc + row);
                }
            }
            *reinterpret_cast<__half2 *>(&sK[kk][2 * c2]) = kz;
            *reinterpret_cast<__half2 *>(&sV[kk][2 * c2]) = vz;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 6; j++) {
            int p = warp + 8 * j;
            if (p >= np) break;
            int pos = pos0 + t0 + p / grp;
            int lo = window > 0 ? pos + 1 - window : 0;
            if (lo < first_kept) lo = first_kept;
            int key = k0 + lane;
            float s = -INFINITY;
            if (key >= lo && key <= pos) {
                float dot = 0.0f;
#pragma unroll 8
                for (int c2 = 0; c2 < 64; c2++) {
                    float2 kf = __half22float2(*reinterpret_cast<const __half2 *>(&sK[lane][2 * c2]));
                    dot += sQ[p][2 * c2] * kf.x + sQ[p][2 * c2 + 1] * kf.y;
                }
                s = dot * scale;
                int dist = pos - key;
                if (dist < ext) {
                    const float *tb = table + (size_t)dist * dr;
                    float b = sR[p][0] * tb[0];
                    for (int k = 1; k < dr; k++) b += sR[p][k] * tb[k];
                    s += b;
                }
            }
            float tmax = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            if (tmax == -INFINITY) continue;  // no key of this tile is visible to this pair
            float mn = fmaxf(m[j], tmax);
            float c = __expf(m[j] - mn);
            float w = s == -INFINITY ? 0.0f : __expf(s - mn);
            float wsum = w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
            l[j] = l[j] * c + wsum;
            float a0 = a[j][0] * c, a1 = a[j][1] * c, a2 = a[j][2] * c, a3 = a[j][3] * c;
            for (int kk = 0; kk < LT_T_KT; kk++) {
                float wk = __shfl_sync(0xffffffffu, w, kk);
                if (wk == 0.0f) continue;
                float2 va = __half22float2(*reinterpret_cast<const __half2 *>(&sV[kk][lane * 4]));
                float2 vb = __half22float2(*reinterpret_cast<const __half2 *>(&sV[kk][lane * 4 + 2]));
                a0 += wk * va.x;
                a1 += wk * va.y;
                a2 += wk * vb.x;
                a3 += wk * vb.y;
            }
            a[j][0] = a0; a[j][1] = a1; a[j][2] = a2; a[j][3] = a3;
            m[j] = mn;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int p = warp + 8 * j;
        if (p >= np) break;
        int t = t0 + p / grp, hh = kh * grp + p % grp;
        float inv = 1.0f / l[j];
        float *o = ctx + ((size_t)t * h + hh) * 128 + lane * 4;
        o[0] = a[j][0] * inv;
        o[1] = a[j][1] * inv;
        o[2] = a[j][2] * inv;
        o[3] = a[j][3] * inv;
    }
}

// --- Inkling 2 attention, key-split for decode ---------------------------------
//
// At batch 1 the tiled kernel above launches one block per KV head (8 here) and
// uses three of each block's eight warps, so most of the card idles while the
// span grows. This splits the visible key range across `ksplit` blocks per KV
// head, each running the same online softmax over its slice, and merges the
// partials afterwards. Split 0 owns the sink's logit (a zero-valued term), the
// others start empty, so the merge is the usual max/renormalise.

#define LT_T_PART 130  // m, l, 128 accumulator values per (pair, split)

__global__ void loop_attn_split_kernel(const float *q, const float *r, const float *sink, const __half *kc,
                                      const __half *vc, const float *table, int n, int h, int kvh, int dr, int ext,
                                      int window, int cap, int pos0, int first_kept, int ksplit, float scale,
                                      float *part, int q4) {
    __shared__ __half sK[LT_T_KT][LT_T_KLD];
    __shared__ __half sV[LT_T_KT][LT_T_KLD];
    __shared__ float sQ[LT_T_MAXP][128];
    __shared__ float sR[LT_T_MAXP][16];
    const int grp = h / kvh;
    const int kh = blockIdx.y, sp = blockIdx.z;
    const int t0 = blockIdx.x * LT_T_QR;
    const int rows = n - t0 < LT_T_QR ? n - t0 : LT_T_QR;
    const int np = rows * grp;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t kv = (size_t)kvh * 128;
    const int q4row = LT_KVROW(q4, kvh);
    for (int i = tid; i < np * 128; i += blockDim.x) {
        int p = i >> 7, dd = i & 127;
        int t = t0 + p / grp, hh = kh * grp + p % grp;
        sQ[p][dd] = q[((size_t)t * h + hh) * 128 + dd];
    }
    for (int i = tid; i < np * dr; i += blockDim.x) {
        int p = i / dr, k = i % dr;
        int t = t0 + p / grp, hh = kh * grp + p % grp;
        sR[p][k] = r[((size_t)t * h + hh) * dr + k];
    }
    const int pos_first = pos0 + t0, pos_last = pos0 + t0 + rows - 1;
    int klo = window > 0 ? pos_first + 1 - window : 0;
    if (klo < first_kept) klo = first_kept;
    if (klo < 0) klo = 0;
    const int len = pos_last >= klo ? pos_last - klo + 1 : 0;
    const int chunk = (len + ksplit - 1) / ksplit;
    const int ks = klo + sp * chunk;
    const int ke_all = klo + (sp + 1) * chunk - 1;
    const int ke = ke_all < pos_last ? ke_all : pos_last;
    float m[6], l[6], a[6][4];
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int p = warp + 8 * j;
        if (sp == 0 && p < np) {
            m[j] = sink[((size_t)(t0 + p / grp) * h + kh * grp + p % grp)];
            l[j] = 1.0f;
        } else {
            m[j] = -INFINITY;
            l[j] = 0.0f;
        }
        a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0.0f;
    }
    __syncthreads();
    for (int k0 = ks; k0 <= ke; k0 += LT_T_KT) {
        // `key <= ke` matters: a split ends mid-tile, and without it the
        // boundary tile's keys past `ke` would be counted by two splits.
        for (int i = tid; i < LT_T_KT * 64; i += blockDim.x) {
            int kk = i >> 6, c2 = i & 63;
            int p = k0 + kk;
            __half2 kz = __float2half2_rn(0.0f), vz = kz;
            if (p <= ke) {
                if (q4 == 2) {
                    size_t row = (size_t)(p % cap) * q4row;
                    const int bb = kh * 4 + (c2 >> 4);
                    const signed char *kb = (const signed char *)kc + row, *vb = (const signed char *)vc + row;
                    const int o = LT_Q8_DATA(bb) + 2 * (c2 & 15);
                    const float kd = loop_q8_scale((const unsigned char *)kb, bb), vd = loop_q8_scale((const unsigned char *)vb, bb);
                    kz = __floats2half2_rn(kb[o] * kd, kb[o + 1] * kd);
                    vz = __floats2half2_rn(vb[o] * vd, vb[o + 1] * vd);
                } else if (q4) {
                    size_t row = (size_t)(p % cap) * q4row;
                    const int bb = kh * 4 + (c2 >> 4);
                    const unsigned char *kb = (const unsigned char *)kc + row, *vb = (const unsigned char *)vc + row;
                    unsigned char kx = kb[LT_Q4_DATA(bb) + (c2 & 15)], vx = vb[LT_Q4_DATA(bb) + (c2 & 15)];
                    float kd = loop_q4_scale(kb, bb), vd = loop_q4_scale(vb, bb);
                    kz = __floats2half2_rn(((kx & 15) - 8) * kd, ((kx >> 4) - 8) * kd);
                    vz = __floats2half2_rn(((vx & 15) - 8) * vd, ((vx >> 4) - 8) * vd);
                } else {
                    size_t row = (size_t)(p % cap) * kv + (size_t)kh * 128 + 2 * c2;
                    kz = *reinterpret_cast<const __half2 *>(kc + row);
                    vz = *reinterpret_cast<const __half2 *>(vc + row);
                }
            }
            *reinterpret_cast<__half2 *>(&sK[kk][2 * c2]) = kz;
            *reinterpret_cast<__half2 *>(&sV[kk][2 * c2]) = vz;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 6; j++) {
            int p = warp + 8 * j;
            if (p >= np) break;
            int pos = pos0 + t0 + p / grp;
            int lo = window > 0 ? pos + 1 - window : 0;
            if (lo < first_kept) lo = first_kept;
            int key = k0 + lane;
            float s = -INFINITY;
            if (key >= lo && key <= pos && key <= ke) {
                float dot = 0.0f;
#pragma unroll 8
                for (int c2 = 0; c2 < 64; c2++) {
                    float2 kf = __half22float2(*reinterpret_cast<const __half2 *>(&sK[lane][2 * c2]));
                    dot += sQ[p][2 * c2] * kf.x + sQ[p][2 * c2 + 1] * kf.y;
                }
                s = dot * scale;
                int dist = pos - key;
                if (dist < ext) {
                    const float *tb = table + (size_t)dist * dr;
                    float b = sR[p][0] * tb[0];
                    for (int k = 1; k < dr; k++) b += sR[p][k] * tb[k];
                    s += b;
                }
            }
            float tmax = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            if (tmax == -INFINITY) continue;
            float mn = fmaxf(m[j], tmax);
            float c = __expf(m[j] - mn);
            float w = s == -INFINITY ? 0.0f : __expf(s - mn);
            float wsum = w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
            l[j] = l[j] * c + wsum;
            float a0 = a[j][0] * c, a1 = a[j][1] * c, a2 = a[j][2] * c, a3 = a[j][3] * c;
            for (int kk = 0; kk < LT_T_KT; kk++) {
                float wk = __shfl_sync(0xffffffffu, w, kk);
                if (wk == 0.0f) continue;
                float2 va = __half22float2(*reinterpret_cast<const __half2 *>(&sV[kk][lane * 4]));
                float2 vb = __half22float2(*reinterpret_cast<const __half2 *>(&sV[kk][lane * 4 + 2]));
                a0 += wk * va.x;
                a1 += wk * va.y;
                a2 += wk * vb.x;
                a3 += wk * vb.y;
            }
            a[j][0] = a0; a[j][1] = a1; a[j][2] = a2; a[j][3] = a3;
            m[j] = mn;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int p = warp + 8 * j;
        if (p >= np) break;
        size_t pair = (size_t)(t0 + p / grp) * h + (kh * grp + p % grp);
        float *o = part + (pair * ksplit + sp) * LT_T_PART;
        if (lane == 0) {
            o[0] = m[j];
            o[1] = l[j];
        }
        o[2 + lane * 4] = a[j][0];
        o[3 + lane * 4] = a[j][1];
        o[4 + lane * 4] = a[j][2];
        o[5 + lane * 4] = a[j][3];
    }
}

// Merge the per-split online softmax states and write the head's rows.
__global__ void loop_attn_combine_kernel(const float *part, int n, int h, int kvh, int ksplit, float *ctx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * h * 128) return;
    int p = i >> 7, d = i & 127;
    const float *g = part + ((size_t)p * ksplit) * LT_T_PART;
    float m = -INFINITY;
    for (int s = 0; s < ksplit; s++) m = fmaxf(m, g[s * LT_T_PART]);
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < ksplit; s++) {
        const float *o = g + (size_t)s * LT_T_PART;
        if (o[0] == -INFINITY) continue;
        float w = __expf(o[0] - m);
        l += o[1] * w;
        acc += o[2 + d] * w;
    }
    ctx[(size_t)p * 128 + d] = l > 0.0f ? acc / l : 0.0f;
}

// --- Inkling 2 decode attention on 4-bit rings (one row, group 3) ---------------
//
// The tiled/split kernels above stage every 32-key tile through shared memory with
// byte loads and keep three of eight warps busy: 100k of q4 KV took 3.4 ms an
// application (33 GB/s of 272). This one streams. A block is (KV head, key split);
// every group of 8 lanes is an independent online-softmax stream over its own keys
// (key = split start + group + 32 i), lane l owning 16 dims of the head's row (half
// of a 32-value block, so one scale), all three query heads of the KV head sharing
// each read. K and V of the next key are in flight while this one is computed, the
// 8 lanes' dot parts meet with three shuffles, the rescale of the accumulator is
// skipped unless the running max moves, and the 32 streams merge once at the end
// into the same (m, l, 128 values) partial the combine kernel above reads.
#define LT_D_THREADS 256
#define LT_D_GROUPS (LT_D_THREADS / 8)

__device__ __forceinline__ float lt_nib(unsigned w, int i) {
    // exact nib as a float: (2^23 + nib) - 2^23
    return __uint_as_float(((w >> (4 * i)) & 15u) | 0x4B000000u) - 8388608.0f;
}

__device__ __forceinline__ float lt_dec_emax(float m, float mn) { return mn == -INFINITY ? 0.0f : __expf(m - mn); }

// A head's 72 bytes in a row are 4 x 16 nibble bytes, then the 4 f16 scales, so a lane's
// 8 data bytes are one aligned 64-bit load and a block's scale one 16-bit load (the
// 18-byte interleave made every load 2-byte). The K dot runs on dp4a: the query is cut
// into 16-bit integers (high and low int8 halves, scale max|q| / 32512, so its error is
// ~1e-5 of the head's largest component), the key's nibbles are the other operand and the
// -8 offset comes off with the query sum. Streams, merge and partials as above.
struct LtDecRaw {
    uint2 kd, vd, kd2, vd2;  // 8-bit rings use all four (16 values a lane); 4-bit ones the first two
    unsigned short ks, vs;
};

// MODE 1: 4-bit segment (72 B). MODE 2: 8-bit segment (136 B: 128 int8, then the 4 f16 scales).
template <int MODE>
__device__ __forceinline__ void lt_dec_load(LtDecRaw &r, const unsigned char *kseg, const unsigned char *vseg, int blk,
                                             int half) {
    if (MODE == 2) {
        const int o = 32 * blk + 16 * half;
        r.kd = *reinterpret_cast<const uint2 *>(kseg + o);
        r.kd2 = *reinterpret_cast<const uint2 *>(kseg + o + 8);
        r.vd = *reinterpret_cast<const uint2 *>(vseg + o);
        r.vd2 = *reinterpret_cast<const uint2 *>(vseg + o + 8);
        r.ks = *reinterpret_cast<const unsigned short *>(kseg + 128 + 2 * blk);
        r.vs = *reinterpret_cast<const unsigned short *>(vseg + 128 + 2 * blk);
        return;
    }
    r.kd = *reinterpret_cast<const uint2 *>(kseg + 16 * blk + 8 * half);
    r.vd = *reinterpret_cast<const uint2 *>(vseg + 16 * blk + 8 * half);
    r.ks = *reinterpret_cast<const unsigned short *>(kseg + 64 + 2 * blk);
    r.vs = *reinterpret_cast<const unsigned short *>(vseg + 64 + 2 * blk);
}

__device__ __forceinline__ unsigned lt_pack4(int a, int b, int c, int d) {
    return (unsigned)(a & 255) | ((unsigned)(b & 255) << 8) | ((unsigned)(c & 255) << 16) | ((unsigned)(d & 255) << 24);
}

template <int MODE>
__global__ __launch_bounds__(LT_D_THREADS, 2) void loop_attn_dec_kernel(
    const float *q, const float *r, const float *sink, const unsigned char *kc, const unsigned char *vc,
    const float *table, int h, int kvh, int dr, int ext, int window, int cap, int pos0, int first_kept, int ksplit,
    float scale, float *part, float *ctx) {
    __shared__ float sAcc[LT_D_THREADS / 32][3][128];
    __shared__ float sM[LT_D_THREADS / 32][3], sL[LT_D_THREADS / 32][3];
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, sub = tid & 7, g = tid >> 3, warp = tid >> 5;
    const int blk = sub >> 1, half = sub & 1;
    const unsigned gmask = 0xFFu << (tid & 24);  // the 8 lanes of this stream: streams exit the key loop at different trips
    const int dim0 = 32 * blk + 16 * half;
    // Queries as integers: eh/el (even dims of a word, high and low bytes), oh/ol (odd dims).
    // MODE 2 keeps the dims in order (word w = dims 4w..4w+3), so only qeh/qel are used, four words each.
    constexpr int NW = MODE == 2 ? 4 : 2;
    unsigned qeh[3][NW], qel[3][NW], qoh[3][2], qol[3][2];
    int qsum[3];
    float qsc[3], rr[3][2];
#pragma unroll
    for (int a = 0; a < 3; a++) {
        const float *qp = q + (size_t)(kh * 3 + a) * 128 + dim0;
        float qf[16], mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            qf[i] = qp[i];
            mx = fmaxf(mx, fabsf(qf[i]));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        const float st = mx > 0.0f ? mx / 32512.0f : 1.0f;
        const float inv = 1.0f / st;
        qsc[a] = st * scale;
        int hi[16], lo[16], sum = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const int v = __float2int_rn(qf[i] * inv);
            hi[i] = (v + 128) >> 8;
            lo[i] = v - hi[i] * 256;
            sum += v;
        }
        qsum[a] = sum;
        if (MODE == 2) {
#pragma unroll
            for (int w = 0; w < NW; w++) {
                qeh[a][w] = lt_pack4(hi[4 * w + 0], hi[4 * w + 1], hi[4 * w + 2], hi[4 * w + 3]);
                qel[a][w] = lt_pack4(lo[4 * w + 0], lo[4 * w + 1], lo[4 * w + 2], lo[4 * w + 3]);
            }
        } else {
#pragma unroll
            for (int w = 0; w < 2; w++) {
                qeh[a][w] = lt_pack4(hi[8 * w + 0], hi[8 * w + 2], hi[8 * w + 4], hi[8 * w + 6]);
                qoh[a][w] = lt_pack4(hi[8 * w + 1], hi[8 * w + 3], hi[8 * w + 5], hi[8 * w + 7]);
                qel[a][w] = lt_pack4(lo[8 * w + 0], lo[8 * w + 2], lo[8 * w + 4], lo[8 * w + 6]);
                qol[a][w] = lt_pack4(lo[8 * w + 1], lo[8 * w + 3], lo[8 * w + 5], lo[8 * w + 7]);
            }
        }
        rr[a][0] = r[(size_t)(kh * 3 + a) * dr + 2 * sub];
        rr[a][1] = r[(size_t)(kh * 3 + a) * dr + 2 * sub + 1];
    }
    int klo = window > 0 ? pos0 + 1 - window : 0;
    if (klo < first_kept) klo = first_kept;
    if (klo < 0) klo = 0;
    const int len = pos0 >= klo ? pos0 - klo + 1 : 0;
    const int chunk = (len + ksplit - 1) / ksplit;
    const int ks = klo + sp * chunk;
    const int ke = ks + chunk - 1 < pos0 ? ks + chunk - 1 : pos0;
    float m[3], l[3], acc[3][16];
#pragma unroll
    for (int a = 0; a < 3; a++) {
        if (sp == 0 && g == 0) {
            m[a] = sink[kh * 3 + a];
            l[a] = 1.0f;
        } else {
            m[a] = -INFINITY;
            l[a] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) acc[a][i] = 0.0f;
    }
    constexpr int SEG = MODE == 2 ? LT_Q8H : 72;
    const size_t rowb = (size_t)kvh * SEG;
    const size_t segoff = (size_t)kh * SEG;
    LtDecRaw cur, nxt;
    int key = ks + g;
    if (key <= ke) {
        size_t row = (size_t)(key % cap) * rowb + segoff;
        lt_dec_load<MODE>(cur, kc + row, vc + row, blk, half);
    }
    for (; key <= ke; key += LT_D_GROUPS) {
        const int kn = key + LT_D_GROUPS;
        if (kn <= ke) {
            size_t row = (size_t)(kn % cap) * rowb + segoff;
            lt_dec_load<MODE>(nxt, kc + row, vc + row, blk, half);
        }
        const unsigned kw[4] = {cur.kd.x, cur.kd.y, cur.kd2.x, cur.kd2.y};
        float sc[3];
        const float kdsc = __half2float(__ushort_as_half(cur.ks));
#pragma unroll
        for (int a = 0; a < 3; a++) {
            int ah = 0, al = 0;
            if (MODE == 2) {
#pragma unroll
                for (int w = 0; w < NW; w++) {
                    ah = __dp4a((int)kw[w], (int)qeh[a][w], ah);
                    al = __dp4a((int)kw[w], (int)qel[a][w], al);
                }
            } else {
#pragma unroll
                for (int w = 0; w < 2; w++) {
                    const unsigned e = kw[w] & 0x0F0F0F0Fu, o = (kw[w] >> 4) & 0x0F0F0F0Fu;
                    ah = __dp4a((int)e, (int)qeh[a][w], ah);
                    ah = __dp4a((int)o, (int)qoh[a][w], ah);
                    al = __dp4a((int)e, (int)qel[a][w], al);
                    al = __dp4a((int)o, (int)qol[a][w], al);
                }
            }
            float s = (float)(ah * 256 + al - (MODE == 2 ? 0 : 8 * qsum[a])) * (qsc[a] * kdsc);
            s += __shfl_xor_sync(gmask, s, 1);
            s += __shfl_xor_sync(gmask, s, 2);
            s += __shfl_xor_sync(gmask, s, 4);
            sc[a] = s;
        }
        const int dist = pos0 - key;
        if (dist < ext) {
            const float *tb = table + (size_t)dist * dr;
            const float t0 = tb[2 * sub], t1 = tb[2 * sub + 1];
#pragma unroll
            for (int a = 0; a < 3; a++) {
                float b = rr[a][0] * t0 + rr[a][1] * t1;
                b += __shfl_xor_sync(gmask, b, 1);
                b += __shfl_xor_sync(gmask, b, 2);
                b += __shfl_xor_sync(gmask, b, 4);
                sc[a] += b;
            }
        }
        float wd[3];
        const float vdsc = __half2float(__ushort_as_half(cur.vs));
#pragma unroll
        for (int a = 0; a < 3; a++) {
            if (sc[a] > m[a]) {
                const float c = lt_dec_emax(m[a], sc[a]);
                l[a] *= c;
#pragma unroll
                for (int i = 0; i < 16; i++) acc[a][i] *= c;
                m[a] = sc[a];
            }
            const float w = __expf(sc[a] - m[a]);
            l[a] += w;
            wd[a] = w * vdsc;
        }
        if (MODE == 2) {
            const unsigned vw[4] = {cur.vd.x, cur.vd.y, cur.vd2.x, cur.vd2.y};
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const float x = (float)((int)(vw[i >> 2] << (24 - 8 * (i & 3))) >> 24);
#pragma unroll
                for (int a = 0; a < 3; a++) acc[a][i] = fmaf(wd[a], x, acc[a][i]);
            }
        } else {
            const unsigned v0 = cur.vd.x, v1 = cur.vd.y;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const float x = lt_nib(i < 8 ? v0 : v1, i & 7) - 8.0f;
#pragma unroll
                for (int a = 0; a < 3; a++) acc[a][i] = fmaf(wd[a], x, acc[a][i]);
            }
        }
        cur = nxt;
    }
    __syncwarp();
#pragma unroll
    for (int off2 = 8; off2 <= 16; off2 <<= 1) {
#pragma unroll
        for (int a = 0; a < 3; a++) {
            const float mo = __shfl_xor_sync(0xffffffffu, m[a], off2), lo = __shfl_xor_sync(0xffffffffu, l[a], off2);
            const float mn = fmaxf(m[a], mo);
            const float cs = lt_dec_emax(m[a], mn), co = lt_dec_emax(mo, mn);
#pragma unroll
            for (int i = 0; i < 16; i++) acc[a][i] = acc[a][i] * cs + __shfl_xor_sync(0xffffffffu, acc[a][i], off2) * co;
            l[a] = l[a] * cs + lo * co;
            m[a] = mn;
        }
    }
    if ((tid & 31) < 8) {
#pragma unroll
        for (int a = 0; a < 3; a++) {
#pragma unroll
            for (int i = 0; i < 16; i++) sAcc[warp][a][dim0 + i] = acc[a][i];
            if (sub == 0) {
                sM[warp][a] = m[a];
                sL[warp][a] = l[a];
            }
        }
    }
    __syncthreads();
    for (int t = tid; t < 3 * 128; t += LT_D_THREADS) {
        const int a = t >> 7, d = t & 127;
        float mx = -INFINITY;
        for (int w = 0; w < LT_D_THREADS / 32; w++) mx = fmaxf(mx, sM[w][a]);
        float lt = 0.0f, at = 0.0f;
        for (int w = 0; w < LT_D_THREADS / 32; w++) {
            const float c = lt_dec_emax(sM[w][a], mx);
            lt += sL[w][a] * c;
            at += sAcc[w][a][d] * c;
        }
        if (ksplit == 1) {  // one split: the sink makes l >= 1, so the merge is a divide; no combine launch
            ctx[(size_t)(kh * 3 + a) * 128 + d] = at / lt;
            continue;
        }
        float *o = part + ((size_t)(kh * 3 + a) * ksplit + sp) * LT_T_PART;
        o[2 + d] = at;
        if (d == 0) {
            o[0] = mx;
            o[1] = lt;
        }
    }
}

static int g_loop_attn_tiled = 2;
static int g_loop_attn_dec = -1;  // streaming decode kernel on 4-bit rings: 1 on (default), 0 off, -1 read the env

extern "C" {
// 2: key-tiled on window layers (default); 1: everywhere; 0: one warp per (row, head).
void wg_loop_set_attn_tiled(int on) { g_loop_attn_tiled = on; }
void wg_loop_set_attn_dec(int on) { g_loop_attn_dec = on; }
}

static float *d_loop_q = NULL, *d_loop_r = NULL, *d_loop_s = NULL, *d_loop_ctx = NULL, *d_loop_part = NULL;
static size_t c_loop_q = 0, c_loop_r = 0, c_loop_s = 0, c_loop_ctx = 0, c_loop_part = 0;

static int loop_attn_launch(const float *dq, const float *dr, const float *ds, const void *kc, const void *vc, const float *table,
                             int n, int h, int kvh, int hd, int dr_, int ext, int window, int cap, int pos0, int first_kept, float scale,
                             float *dctx, int q4) {
    (void)hd;
    // One decode row on a 4-bit ring: the streaming kernel (any window; `WEAVER_LOOP_ATTN_DEC=0` for the old path).
    if (q4 && n == 1 && h == kvh * 3 && dr_ == 16 && ext <= 1024) {
        static int dkeys = 0, dmax = 0;
        if (g_loop_attn_dec < 0) {
            const char *e = getenv("WEAVER_LOOP_ATTN_DEC");
            g_loop_attn_dec = e ? atoi(e) : 1;
        }
        const int dec = g_loop_attn_dec;
        if (!dkeys) {
            const char *k = getenv("WEAVER_LOOP_ATTN_DEC_KEYS"), *x = getenv("WEAVER_LOOP_ATTN_DEC_MAX");
            dkeys = k && atoi(k) > 0 ? atoi(k) : 2048;
            dmax = x && atoi(x) > 0 ? atoi(x) : 128;
        }
        int klo = window > 0 ? pos0 + 1 - window : 0;
        if (klo < first_kept) klo = first_kept;
        if (klo < 0) klo = 0;
        int span = pos0 + 1 - klo;
        int ksplit = (span + dkeys - 1) / dkeys;
        if (ksplit > dmax) ksplit = dmax;
        if (ksplit < 1) ksplit = 1;
        if (dec && loop_grow((void **)&d_loop_part, &c_loop_part, (size_t)h * ksplit * LT_T_PART * 4) == 0) {
            dim3 gs(kvh, ksplit);
            if (q4 == 2)
                loop_attn_dec_kernel<2><<<gs, LT_D_THREADS, 0, g_stream>>>(dq, dr, ds, (const unsigned char *)kc, (const unsigned char *)vc,
                                                                          table, h, kvh, dr_, ext, window, cap, pos0, first_kept, ksplit, scale,
                                                                          d_loop_part, dctx);
            else
                loop_attn_dec_kernel<1><<<gs, LT_D_THREADS, 0, g_stream>>>(dq, dr, ds, (const unsigned char *)kc, (const unsigned char *)vc,
                                                                          table, h, kvh, dr_, ext, window, cap, pos0, first_kept, ksplit, scale,
                                                                          d_loop_part, dctx);
            if (ksplit > 1) loop_attn_combine_kernel<<<(h * 128 + 255) / 256, 256, 0, g_stream>>>(d_loop_part, 1, h, kvh, ksplit, dctx);
            return cudaGetLastError() == cudaSuccess ? 0 : -6;
        }
    }
    // 2 (default): tiled on window layers, and on full layers for a decode-sized
    // row count. During prefill the tiled kernel was slower on full layers at 8k
    // (106 s vs 60 s); at decode it is faster (30.3 vs 35.0 ms a token at 1k,
    // measured 2026-11-25), so the choice follows `n`.
    // 1: everywhere; 0: never.
    if (g_loop_attn_tiled && h / kvh <= 3 && dr_ <= 16 && (g_loop_attn_tiled == 1 || window > 0 || n <= 8)) {
        // Decode on a full layer: split the visible span across blocks so the
        // card is not limited to one block per KV head (see the split kernel).
        int klo = window > 0 ? pos0 + 1 - window : 0;
        if (klo < first_kept) klo = first_kept;
        if (klo < 0) klo = 0;
        int span = pos0 + n - klo;
        // 512 keys a split, at most 64 (was 2048 and 16: 0.73 -> 0.54 ms a layer at 16k,
        // 2.8 -> 2.0 ms at 64k; the card wants ~190 blocks, not 8 x 8).
        static int sk = 0, smax = 0;
        if (!sk) {
            const char *e = getenv("WEAVER_LOOP_ATTN_SPLIT_KEYS"), *m = getenv("WEAVER_LOOP_ATTN_KSPLIT_MAX");
            sk = e && atoi(e) > 0 ? atoi(e) : 512;
            smax = m && atoi(m) > 0 ? atoi(m) : 64;
        }
        int ksplit = (window > 0 || n > 8) ? 1 : (span + sk - 1) / sk;
        if (ksplit > smax) ksplit = smax;
        // `WEAVER_LOOP_ATTN_KSPLIT` pins the split count (1 disables it); it exists
        // so the split path can be A/B'd and compared with the tiled one.
        if (const char *ks = getenv("WEAVER_LOOP_ATTN_KSPLIT")) ksplit = atoi(ks);
        if (ksplit < 1) ksplit = 1;
        if (ksplit > 128) ksplit = 128;
        if (ksplit > 1 && loop_grow((void **)&d_loop_part, &c_loop_part, (size_t)n * h * ksplit * LT_T_PART * 4) == 0) {
            dim3 gs((n + LT_T_QR - 1) / LT_T_QR, kvh, ksplit);
            loop_attn_split_kernel<<<gs, 256, 0, g_stream>>>(dq, dr, ds, (const __half *)kc,
                                                            (const __half *)vc, table, n, h, kvh, dr_, ext, window, cap,
                                                            pos0, first_kept, ksplit, scale, d_loop_part, q4);
            int pairs = n * h * 128;
            loop_attn_combine_kernel<<<(pairs + 255) / 256, 256, 0, g_stream>>>(d_loop_part, n, h, kvh, ksplit, dctx);
        } else {
            dim3 grid((n + LT_T_QR - 1) / LT_T_QR, kvh);
            loop_attn_tiled_kernel<<<grid, 256, 0, g_stream>>>(dq, dr, ds, (const __half *)kc,
                                                             (const __half *)vc, table, n, h, kvh, dr_, ext, window, cap,
                                                             pos0, first_kept, scale, dctx, q4);
        }
    } else {
        int jobs = n * h;
        loop_attn_kernel<<<(jobs + LT_AW - 1) / LT_AW, LT_AW * 32, 0, g_stream>>>(
            dq, dr, ds, (const __half *)kc, (const __half *)vc, table, n, h, kvh, dr_, ext, window, cap,
            pos0, first_kept, scale, dctx, q4);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -6;
}

extern "C" {

// ctx[n x h x 128] for rows at positions pos0..pos0+n, whose keys are already
// in `kc`/`vc`. `window` 0 means full attention. Requires head_dim 128 and
// a relative extent of at most 1024.
int wg_loop_attn(const float *q, const float *r, const float *sink, const void *kc, const void *vc, const float *table,
                int n, int h, int kvh, int hd, int dr, int ext, int window, int cap, int pos0, int first_kept, float scale,
                float *ctx_host, int q4) {
    // Distinct codes so a refusal says where: -2 geometry, -3 device scratch,
    // -4 pinned staging, -5 copies, -6 launch, -7 sync.
    if (hd != 128 || ext > LT_PROF || n <= 0 || h % kvh != 0) return -2;
    if (wg_streams() != 0) return -6;
    size_t nq = (size_t)n * h * hd, nr = (size_t)n * h * dr, ns = (size_t)n * h;
    if (loop_grow((void **)&d_loop_q, &c_loop_q, nq * 4) || loop_grow((void **)&d_loop_r, &c_loop_r, nr * 4) ||
        loop_grow((void **)&d_loop_s, &c_loop_s, ns * 4) || loop_grow((void **)&d_loop_ctx, &c_loop_ctx, nq * 4))
        return -3;
    if (wg_ensure_host(nq) != 0) return -4;
    memcpy(h_x, q, nq * 4);
    if (cudaMemcpyAsync(d_loop_q, h_x, nq * 4, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -5;
    if (cudaMemcpyAsync(d_loop_r, r, nr * 4, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -5;
    if (cudaMemcpyAsync(d_loop_s, sink, ns * 4, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -5;
    {
        int rc = loop_attn_launch(d_loop_q, d_loop_r, d_loop_s, kc, vc, table, n, h, kvh, hd, dr, ext, window, cap, pos0, first_kept, scale, d_loop_ctx, q4);
        if (rc != 0) return rc;
    }
    if (cudaGetLastError() != cudaSuccess) return -6;
    if (cudaMemcpyAsync(h_out, d_loop_ctx, nq * 4, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -5;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -7;
    memcpy(ctx_host, h_out, nq * 4);
    return 0;
}

// Write `bytes` bytes into a device ring at `slot0` (no wrap inside one call;
// the caller splits).
int wg_loop_kv_put(void *dst, const uint8_t *src, size_t bytes) {
    if (wg_streams() != 0) return -1;
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
    return (int)cudaStreamSynchronize(g_stream);
}

}  // extern "C"

// =============================================================================
// Inkling 2: device-resident dense decode (one token, n == 1)
//
// The residual stream (the depth mixture's blocks), the convolution histories and
// every intermediate of a layer stay on the card; a layer is a handful of launches
// and one small readback (the router's chosen experts, for the pager). Everything
// here takes device pointers and only enqueues on g_stream. The arithmetic follows
// the host reference op for op (same eps placement, same summation order within a
// row where the host has one), so the host path stays the reference.
// =============================================================================

#define INK_BLOCK 256

// Sum over the block; every thread gets the same value. `sh` holds 32 floats.
__device__ __forceinline__ float ink_block_sum(float v, float *sh) {
    v = wg_warp_reduce(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    const int nw = (blockDim.x + 31) >> 5;
    for (int i = 0; i < nw; i++) t += sh[i];
    return t;
}

// out[q] = depth mixture of `nsrc` contiguous sources (blocks, then the partial)
// for query q; optionally followed by `x * rsqrt(mean(x^2) + eps) * nw[q]`.
// One block per query.
__global__ void ink_mix_kernel(const float *src, int nsrc, int d, const float *queries, int normv, const float *nw,
                               float eps, float *out) {
    __shared__ float sh[32];
    __shared__ float inv[32], wt[32];
    const float *q = queries + (size_t)blockIdx.x * d;
    const float dscale = rsqrtf((float)d);
    // One warp per source (eight at a time): the sums are independent.
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < nsrc; base += INK_BLOCK / 32) {
        const int s = base + wp;
        if (s < nsrc) {
            const float *x = src + (size_t)s * d;
            float ss = 0.0f, dd = 0.0f;
            for (int i = lane; i < d; i += 32) {
                const float v = x[i];
                ss += v * v;
                dd += v * q[i];
            }
            ss = wg_warp_reduce(ss);
            dd = wg_warp_reduce(dd);
            if (lane == 0) {
                const float iv = 1.0f / sqrtf(ss / (float)d + 1e-6f);
                inv[s] = iv;
                wt[s] = dd * iv * dscale;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int s = 0; s < nsrc; s++) m = fmaxf(m, wt[s]);
        float sum = 0.0f;
        for (int s = 0; s < nsrc; s++) {
            wt[s] = expf(wt[s] - m);
            sum += wt[s];
        }
        for (int s = 0; s < nsrc; s++) wt[s] /= sum;
    }
    __syncthreads();
    float *o = out + (size_t)blockIdx.x * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < nsrc; s++) {
            const float x = src[(size_t)s * d + i];
            a += wt[s] * (normv ? x * inv[s] : x);
        }
        o[i] = a;
        ss += a * a;
    }
    if (nw) {
        ss = ink_block_sum(ss, sh);
        const float iv = 1.0f / sqrtf(ss / (float)d + eps);
        const float *w = nw + (size_t)blockIdx.x * d;
        for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = o[i] * iv * w[i];
    }
}

// out[v] = x[v] * rsqrt(mean(x[v]^2) + eps) * w[v]; one block per vector.
__global__ void ink_rmsw_kernel(const float *x, const float *w, int d, float eps, float *out) {
    __shared__ float sh[32];
    const float *xv = x + (size_t)blockIdx.x * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += xv[i] * xv[i];
    ss = ink_block_sum(ss, sh);
    const float iv = 1.0f / sqrtf(ss / (float)d + eps);
    const float *wv = w + (size_t)blockIdx.x * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[(size_t)blockIdx.x * d + i] = xv[i] * iv * wv[i];
}

// cat = [rms(dest), rms(msg)] (no weights, eps 1e-6).
__global__ void ink_cat_kernel(const float *dest, const float *msg, int d, float *cat) {
    __shared__ float sh[32];
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        a += dest[i] * dest[i];
        b += msg[i] * msg[i];
    }
    a = ink_block_sum(a, sh);
    b = ink_block_sum(b, sh);
    const float ia = 1.0f / sqrtf(a / (float)d + 1e-6f), ib = 1.0f / sqrtf(b / (float)d + 1e-6f);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        cat[i] = dest[i] * ia;
        cat[d + i] = msg[i] * ib;
    }
}

// v = (1 - tanh f) dest + tanh g msg, then (nw != null) the weighted RMS norm.
__global__ void ink_ctrl_comb_kernel(const float *dest, const float *msg, const float *g, const float *f, int d,
                                     const float *nw, float eps, float *out) {
    __shared__ float sh[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = (1.0f - tanhf(f[i])) * dest[i] + tanhf(g[i]) * msg[i];
        out[i] = v;
        ss += v * v;
    }
    if (nw) {
        ss = ink_block_sum(ss, sh);
        const float iv = 1.0f / sqrtf(ss / (float)d + eps);
        for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] = out[i] * iv * nw[i];
    }
}

// Static width-W causal convolution of one row; advances the history. `mode` 0
// writes out, 1 adds to it (the residual).
__global__ void ink_conv_static_kernel(const float *x, float *hist, const float *w, int c, int width, int mode, float *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c) return;
    const int h = width - 1;
    const float scale = rsqrtf((float)(width + 1));
    float hv[8];
    for (int l = 0; l < h; l++) hv[l] = hist[(size_t)l * c + i];
    const float xi = x[i];
    float f = 0.0f;
    for (int j = 0; j < width; j++) {
        const int l = width - 1 - j;  // tap j multiplies x_{t - l}
        f += w[(size_t)i * width + j] * (l == 0 ? xi : hv[h - l]);
    }
    const float r = (xi + f) * scale;
    if (mode) out[i] += r; else out[i] = r;
    for (int l = 0; l + 1 < h; l++) hist[(size_t)l * c + i] = hv[l + 1];
    if (h > 0) hist[(size_t)(h - 1) * c + i] = xi;
}

// One 4-bit KV block write, same numbers as `kv_q4_pack` on the host. `v` is this
// lane's value of a 32-value block; `blk` its 16 nibble bytes, `sc` its f16 scale.
__device__ __forceinline__ void ink_q4_store(float v, uint8_t *blk, uint8_t *sc) {
    const int lane = threadIdx.x & 31;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 7.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    int q = (int)roundf(v * inv);
    q = (q < -8 ? -8 : (q > 7 ? 7 : q)) + 8;
    const int nb = __shfl_down_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) blk[lane >> 1] = (uint8_t)(q | (nb << 4));
    if (lane == 0) {
        const __half hd = __float2half_rn(d);
        *reinterpret_cast<__half *>(sc) = hd;  // one aligned 16-bit store (two byte stores lost the low byte)
    }
}

// 8-bit twin of `ink_q4_store`, same numbers as `kv_q8_pack` on the host.
__device__ __forceinline__ void ink_q8_store(float v, uint8_t *blk, uint8_t *sc) {
    const int lane = threadIdx.x & 31;
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    int q = (int)roundf(v * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    blk[lane] = (uint8_t)(int8_t)q;
    if (lane == 0) {
        const __half hd = __float2half_rn(d);
        *reinterpret_cast<__half *>(sc) = hd;  // one aligned 16-bit store (two byte stores lost the low byte)
    }
}

struct InkPrep {
    int h, kvh, hd, dr, width, dynamic, q4, value_norm;
    float qk_clip, rel_clip, tau, eps;
    int slot, cap;
};

// One block (128 threads) per head vector: q heads (with their relative-bias
// vector), then K heads (convolve, clip, store), then V heads (convolve, RMS, store).
__global__ void ink_qkv_kernel(InkPrep p, float *q, const float *qscale, float *r, const float *rscale,
                               const float *kraw, const float *vraw, const float *genk, const float *genv,
                               const float *kw, const float *vw, float *khist, float *vhist, uint8_t *kring,
                               uint8_t *vring) {
    __shared__ float sh[32];
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < p.h) {
        float x = q[b * p.hd + t] * qscale[b * p.hd + t];
        const float n = sqrtf(ink_block_sum(x * x, sh));
        q[b * p.hd + t] = x * (fminf(p.qk_clip / (n + 1e-6f), 1.0f) * p.tau);
        float y = t < p.dr ? r[b * p.dr + t] * rscale[b * p.dr + t] : 0.0f;
        const float m = sqrtf(ink_block_sum(y * y, sh));
        if (t < p.dr) r[b * p.dr + t] = y * (fminf(p.rel_clip / (m + 1e-6f), 1.0f) * p.tau);
        return;
    }
    const bool isv = b >= p.h + p.kvh;
    const int kh = isv ? b - p.h - p.kvh : b - p.h;
    const int c = p.kvh * p.hd;
    const int i = kh * p.hd + t;
    const float *raw = isv ? vraw : kraw;
    float *hist = isv ? vhist : khist;
    const float *w = isv ? vw : kw;
    const float *gen = isv ? genv : genk;
    const int h = p.width - 1;
    float hv[8];
    for (int l = 0; l < h; l++) hv[l] = hist[(size_t)l * c + i];
    const float xi = raw[i];
    float f = 0.0f;
    float out;
    if (p.dynamic) {
        const float scale = rsqrtf((float)(2 * p.width + 1));
        for (int l = 0; l < p.width; l++) {
            const float lag = l == 0 ? xi : hv[h - l];
            f += lag * (w[(size_t)l * c + i] + gen[kh * p.width + l]);
        }
        out = (xi + f) * scale;
    } else {
        const float scale = rsqrtf((float)(p.width + 1));
        for (int j = 0; j < p.width; j++) {
            const int l = p.width - 1 - j;
            f += w[(size_t)i * p.width + j] * (l == 0 ? xi : hv[h - l]);
        }
        out = (xi + f) * scale;
    }
    for (int l = 0; l + 1 < h; l++) hist[(size_t)l * c + i] = hv[l + 1];
    if (h > 0) hist[(size_t)(h - 1) * c + i] = xi;
    const float ss = ink_block_sum(out * out, sh);
    if (!isv) {
        out *= fminf(p.qk_clip / (sqrtf(ss) + 1e-6f), 1.0f);
    } else if (p.value_norm) {
        out *= 1.0f / sqrtf(ss / (float)p.hd + p.eps);
    }
    uint8_t *ring = isv ? vring : kring;
    if (p.q4 == 2) {
        uint8_t *row = ring + (size_t)p.slot * (p.kvh * LT_Q8H);
        ink_q8_store(out, row + LT_Q8_DATA(i >> 5), row + LT_Q8_SCALE(i >> 5));
    } else if (p.q4) {
        const int rowb = (c / 32) * 18;
        uint8_t *row = ring + (size_t)p.slot * rowb;
        ink_q4_store(out, row + LT_Q4_DATA(i >> 5), row + LT_Q4_SCALE(i >> 5));
    } else {
        ((__half *)ring)[(size_t)p.slot * c + i] = __float2half_rn(out);
    }
}

__global__ void ink_gate_kernel(float *ctx, const float *gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ctx[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// Router top-k on one warp: sigmoid scores, selection by score (+ bias), ties to the
// lower index, weights s / (sum of chosen + 1e-20) * scale. out: idx[k] then w[k]
// (as int / float words).
__global__ void ink_route_kernel(const float *scores, const float *bias0, const float *bias1, const float *bias2, int ne,
                                 int k, float scale, int use_bias, unsigned *out) {
    // Block v routes score vector v with layer v's bias (up to three vectors).
    scores += (size_t)blockIdx.x * ne;
    out += (size_t)blockIdx.x * 2 * k;
    const float *bias = blockIdx.x == 0 ? bias0 : (blockIdx.x == 1 ? bias1 : bias2);
    extern __shared__ float rs[];  // ne sigmoid scores, then ne choice values
    float *s = rs, *ch = rs + ne;
    const int lane = threadIdx.x;
    for (int e = lane; e < ne; e += 32) {
        const float v = 1.0f / (1.0f + expf(-scores[e]));
        s[e] = v;
        ch[e] = use_bias ? v + bias[e] : v;
    }
    __syncwarp();
    float total = 0.0f;
    int sel[16];
    for (int j = 0; j < k; j++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int e = lane; e < ne; e += 32) {
            if (ch[e] > bv) { bv = ch[e]; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel[j] = bi;
        total += s[bi];
        if (lane == 0) ch[bi] = -INFINITY;
        __syncwarp();
    }
    if (lane == 0) {
        total += 1e-20f;
        for (int j = 0; j < k; j++) {
            out[j] = (unsigned)sel[j];
            out[k + j] = __float_as_uint(s[sel[j]] / total * scale);
        }
    }
}

__global__ void ink_softcap_kernel(float *x, int n, int unpadded, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i >= unpadded) { x[i] = -INFINITY; return; }
    if (cap > 0.0f) x[i] = cap * tanhf(x[i] / cap);
}

extern "C" {

int wg_ink_mix(const float *src, int nsrc, int d, const float *queries, int nq, int normv, const float *nw, float eps,
              float *out) {
    if (wg_streams() != 0 || nsrc <= 0 || nsrc > 32) return -1;
    ink_mix_kernel<<<nq, INK_BLOCK, 0, g_stream>>>(src, nsrc, d, queries, normv, nw, eps, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_rmsw(const float *x, const float *w, int d, int nv, float eps, float *out) {
    if (wg_streams() != 0) return -1;
    ink_rmsw_kernel<<<nv, INK_BLOCK, 0, g_stream>>>(x, w, d, eps, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_cat(const float *dest, const float *msg, int d, float *cat) {
    if (wg_streams() != 0) return -1;
    ink_cat_kernel<<<1, INK_BLOCK, 0, g_stream>>>(dest, msg, d, cat);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_ctrl_comb(const float *dest, const float *msg, const float *g, const float *f, int d, const float *nw,
                    float eps, float *out) {
    if (wg_streams() != 0) return -1;
    ink_ctrl_comb_kernel<<<1, INK_BLOCK, 0, g_stream>>>(dest, msg, g, f, d, nw, eps, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_conv_static(const float *x, float *hist, const float *w, int c, int width, int mode, float *out) {
    if (wg_streams() != 0 || width > 8) return -1;
    ink_conv_static_kernel<<<(c + 255) / 256, 256, 0, g_stream>>>(x, hist, w, c, width, mode, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_qkv(int h, int kvh, int hd, int dr, int width, int dynamic, int q4, int value_norm, float qk_clip,
              float rel_clip, float tau, float eps, int slot, int cap, float *q, const float *qscale, float *r,
              const float *rscale, const float *kraw, const float *vraw, const float *genk, const float *genv,
              const float *kw, const float *vw, float *khist, float *vhist, void *kring, void *vring) {
    if (wg_streams() != 0 || hd != 128 || dr > 128 || width > 8) return -1;
    InkPrep p = {h, kvh, hd, dr, width, dynamic, q4, value_norm, qk_clip, rel_clip, tau, eps, slot, cap};
    ink_qkv_kernel<<<h + 2 * kvh, 128, 0, g_stream>>>(p, q, qscale, r, rscale, kraw, vraw, genk, genv, kw, vw, khist,
                                                      vhist, (uint8_t *)kring, (uint8_t *)vring);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Attention for one decode row on device q / r / sink, ctx left on the card.
int wg_ink_attn(const float *q, const float *r, const float *sink, const void *kc, const void *vc, const float *table,
               int h, int kvh, int hd, int dr, int ext, int window, int cap, int pos0, int first_kept, float scale,
               float *ctx, int q4) {
    if (hd != 128 || ext > LT_PROF || h % kvh != 0) return -2;
    if (wg_streams() != 0) return -6;
    static int timing = -1;
    if (timing < 0) timing = getenv("WEAVER_ATTN_EVENTS") != NULL;
    if (!timing) return loop_attn_launch(q, r, sink, kc, vc, table, 1, h, kvh, hd, dr, ext, window, cap, pos0, first_kept, scale, ctx, q4);
    // `WEAVER_ATTN_EVENTS=1`: device time of every decode attention call (kernels only, no host gaps), summed
    // by full / window layer and printed at exit. Reading the events syncs, so run it for the numbers, not the speed.
    struct Rec { cudaEvent_t a, b; int window; };
    static std::vector<Rec> recs;
    struct Report {
        ~Report() {
            double t[2] = {0, 0};
            long n[2] = {0, 0};
            for (auto &r : recs) {
                float ms = 0;
                cudaEventSynchronize(r.b);
                cudaEventElapsedTime(&ms, r.a, r.b);
                t[r.window > 0] += ms;
                n[r.window > 0]++;
            }
            fprintf(stderr, "attn events: full %ld calls %.3f ms (%.3f each), window %ld calls %.3f ms (%.3f each)\n", n[0], t[0],
                    n[0] ? t[0] / n[0] : 0.0, n[1], t[1], n[1] ? t[1] / n[1] : 0.0);
        }
    };
    static Report report;
    Rec r_;
    cudaEventCreate(&r_.a);
    cudaEventCreate(&r_.b);
    r_.window = window;
    cudaEventRecord(r_.a, g_stream);
    int rc = loop_attn_launch(q, r, sink, kc, vc, table, 1, h, kvh, hd, dr, ext, window, cap, pos0, first_kept, scale, ctx, q4);
    cudaEventRecord(r_.b, g_stream);
    recs.push_back(r_);
    return rc;
}

int wg_ink_gate(float *ctx, const float *gate, int n) {
    if (wg_streams() != 0) return -1;
    ink_gate_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(ctx, gate, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_route(const float *scores, const float *bias0, const float *bias1, const float *bias2, int nvec, int ne, int k,
                float scale, int use_bias, unsigned *out) {
    if (wg_streams() != 0 || k > 16 || ne > 4096 || nvec < 1 || nvec > 3) return -1;
    ink_route_kernel<<<nvec, 32, (size_t)2 * ne * sizeof(float), g_stream>>>(scores, bias0, bias1, bias2, ne, k, scale,
                                                                          use_bias, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int wg_ink_softcap(float *x, int n, int unpadded, float cap) {
    if (wg_streams() != 0) return -1;
    ink_softcap_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(x, n, unpadded, cap);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// `wg_loop_moe` with x and the output already on the card: no staging, no sync.
int wg_ink_moe(int fmt, const WgLoopExpert *tab_host, int n, int d, int inter, float gc, float uc, const float *x,
              float *out) {
    if (n <= 0 || d <= 0 || inter <= 0 || wg_streams() != 0) return -1;
    if (d_loop_tabcap < n) {
        if (d_loop_tab) cudaFree(d_loop_tab);
        if (cudaMalloc((void **)&d_loop_tab, (size_t)n * sizeof(WgLoopExpert)) != cudaSuccess) {
            d_loop_tab = NULL;
            d_loop_tabcap = 0;
            cudaGetLastError();
            return -1;
        }
        d_loop_tabcap = n;
    }
    size_t need = (size_t)n * (size_t)(2 * inter > d ? 2 * inter : d);
    if (d_loop_cap < need) {
        cudaFree(d_loop_gu);
        cudaFree(d_loop_act);
        cudaFree(d_loop_y);
        d_loop_gu = d_loop_act = d_loop_y = NULL;
        d_loop_cap = 0;
        if (cudaMalloc((void **)&d_loop_gu, need * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&d_loop_act, need * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&d_loop_y, need * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        d_loop_cap = need;
    }
    if (cudaMemcpyAsync(d_loop_tab, tab_host, (size_t)n * sizeof(WgLoopExpert), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess)
        return -1;
    // The staged table is pageable host memory: the runtime copies it before the
    // call returns, so the caller may reuse it.
    int rows13 = 2 * inter;
    // Native GGUF blobs (`fmt & 0x10000`) take the native kernels, exactly as in
    // `wg_loop_moe`; the activation and the sum are shared.
    const int nat = fmt & 0x10000;
    dim3 g1((rows13 + LT_GEMV_RPB - 1) / LT_GEMV_RPB, n);
    if (nat) {
        if (nat_gemv((fmt >> 8) & 255, n, d_loop_tab, 0, rows13, d, x, 0, d_loop_gu)) return -1;
    } else {
        loop_gemv_kernel<<<g1, 256, 0, g_stream>>>(fmt, d_loop_tab, 0, rows13, d, x, 0, d_loop_gu);
    }
    const bool fuse = nat && nat2_eligible(fmt & 255, inter, 2 * inter) && gc > 0.0f && uc > 0.0f;
    if (!fuse) loop_act_kernel<<<(n * inter + 255) / 256, 256, 0, g_stream>>>(d_loop_tab, n, inter, d_loop_gu, gc, uc, d_loop_act);
    dim3 g2((d + LT_GEMV_RPB - 1) / LT_GEMV_RPB, n);
    if (nat) {
        if (fuse ? nat_gemv(fmt & 255, n, d_loop_tab, 1, d, inter, d_loop_gu, 2 * inter, d_loop_y, gc, uc)
                 : nat_gemv(fmt & 255, n, d_loop_tab, 1, d, inter, d_loop_act, inter, d_loop_y))
            return -1;
    } else {
        loop_gemv_kernel<<<g2, 256, 0, g_stream>>>(fmt, d_loop_tab, 1, d, inter, d_loop_act, inter, d_loop_y);
    }
    loop_sum_kernel<<<(d + 255) / 256, 256, 0, g_stream>>>(n, d, d_loop_y, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

}  // extern "C"

// ============================================================================
// Inkling 2 prefill on the card, device-resident (wg_pf_*)
// ============================================================================
//
// A prefill chunk used to bounce between host and card at every op: the depth
// mixture, the controllers, the convolutions, the L2 clips and the residual
// adds ran on the CPU over n x 2304 floats, once per layer application, and
// were the bulk of the time. These entry points take *device* buffers (floats,
// row-major, one row per token) and launch on the compute stream without
// synchronising (except the explicit copies out), so a whole layer application
// is a train of launches. Every kernel mirrors its host counterpart in
// loopedtrans/{kv,layer,model}.rs operation for operation.

#define PF_MAXSRC 12

struct PfSrcs {
    const float *p[PF_MAXSRC];
};

static int pf_rc(void) { return cudaGetLastError() == cudaSuccess ? 0 : -1; }

// One block per row: score each source (blocks, then the partial) against each
// of `nq` queries on its RMS-normalised row, softmax, and mix.
__global__ __launch_bounds__(256) void pf_mix_kernel(PfSrcs sr, int S, const float *qs, int nq, int normalize, int n,
                                                     int d, float *out) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float acc[PF_MAXSRC * 5];
#pragma unroll
    for (int j = 0; j < PF_MAXSRC * 5; j++) acc[j] = 0.f;
    for (int i = tid; i < d; i += 256) {
#pragma unroll
        for (int s = 0; s < PF_MAXSRC; s++) {
            if (s < S) {
                const float x = sr.p[s][(size_t)t * d + i];
                acc[s * 5] += x * x;
#pragma unroll
                for (int k = 0; k < 4; k++)
                    if (k < nq) acc[s * 5 + 1 + k] += x * qs[(size_t)k * d + i];
            }
        }
    }
    __shared__ float red[8][PF_MAXSRC * 5];
#pragma unroll
    for (int j = 0; j < PF_MAXSRC * 5; j++) {
        float v = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp][j] = v;
    }
    __syncthreads();
    __shared__ float tot[PF_MAXSRC * 5];
    if (tid < PF_MAXSRC * 5) {
        float v = 0.f;
        for (int w = 0; w < 8; w++) v += red[w][tid];
        tot[tid] = v;
    }
    __syncthreads();
    __shared__ float wgt[4][PF_MAXSRC];
    __shared__ float inv[PF_MAXSRC];
    if (tid == 0) {
        for (int s = 0; s < S; s++) inv[s] = 1.0f / sqrtf(tot[s * 5] / (float)d + 1e-6f);
        const float isq = 1.0f / sqrtf((float)d);
        for (int k = 0; k < nq; k++) {
            float m = -INFINITY;
            for (int s = 0; s < S; s++) {
                float v = tot[s * 5 + 1 + k] * inv[s] * isq;
                wgt[k][s] = v;
                m = fmaxf(m, v);
            }
            float z = 0.f;
            for (int s = 0; s < S; s++) {
                float e = expf(wgt[k][s] - m);
                wgt[k][s] = e;
                z += e;
            }
            for (int s = 0; s < S; s++) wgt[k][s] /= z;
        }
    }
    __syncthreads();
    for (int i = tid; i < d; i += 256) {
        for (int k = 0; k < nq; k++) {
            float o = 0.f;
            for (int s = 0; s < S; s++) {
                const float x = sr.p[s][(size_t)t * d + i];
                o += wgt[k][s] * (normalize ? x * inv[s] : x);
            }
            out[((size_t)k * n + t) * d + i] = o;
        }
    }
}

__global__ __launch_bounds__(256) void pf_rms_kernel(const float *x, long ldx, float *out, long ldo, const float *w,
                                                     int d, float eps) {
    const int t = blockIdx.x;
    const float *xr = x + (long)t * ldx;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) ss += xr[i] * xr[i];
    __shared__ float red[8];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float inv = 1.0f / sqrtf(tot / (float)d + eps);
    float *o = out + (long)t * ldo;
    for (int i = threadIdx.x; i < d; i += 256) o[i] = w ? xr[i] * inv * w[i] : xr[i] * inv;
}

__global__ void pf_ctrl_tail_kernel(const float *dest, const float *msg, const float *g, const float *f, float *out,
                                    long cnt) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cnt) out[i] = (1.0f - tanhf(f[i])) * dest[i] + tanhf(g[i]) * msg[i];
}

__global__ void pf_add_kernel(const float *a, const float *b, float *out, long cnt) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cnt) out[i] = a[i] + b[i];
}

__global__ void pf_gate_kernel(float *ctx, const float *gate, long cnt) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cnt) ctx[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// Width-W causal convolutions over [history ++ x]. Static taps (`gen` NULL):
// w[c * W + j], oldest tap first. Dynamic taps: static_w[lag * C + c] plus the
// per-head generated coefficient.
__global__ void pf_conv_kernel(const float *x, const float *hist, const float *w, const float *gen, int C, int W,
                               int heads, int n, float *out) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n * C) return;
    const int t = (int)(idx / C), i = (int)(idx % C), h = W - 1;
    float f = 0.f, scale;
    if (!gen) {
        for (int j = 0; j < W; j++) {
            const int e = t + j;
            const float v = e < h ? hist[(long)e * C + i] : x[(long)(e - h) * C + i];
            f += w[i * W + j] * v;
        }
        scale = 1.0f / sqrtf((float)(W + 1));
    } else {
        const int per = C / heads, hd = i / per, gw = heads * W;
        for (int l = 0; l < W; l++) {
            const int e = h + t - l;
            const float v = e < h ? hist[(long)e * C + i] : x[(long)(e - h) * C + i];
            f += v * (w[l * C + i] + gen[(long)t * gw + hd * W + l]);
        }
        scale = 1.0f / sqrtf((float)(2 * W + 1));
    }
    out[idx] = (x[idx] + f) * scale;
}

// The last W-1 rows of [history ++ x].
__global__ void pf_hist_kernel(const float *hist, const float *x, int n, int C, int W, float *nh) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int h = W - 1;
    if (idx >= (long)h * C) return;
    const int r = (int)(idx / C), i = (int)(idx % C), e = n + r;
    nh[idx] = e < h ? hist[(long)e * C + i] : x[(long)(e - h) * C + i];
}

// Per-vector ops, one warp each, over x[n][nvec][vlen]. mode 0: scale by the
// optional per-channel `scale`, clip to L2 norm `thr`, multiply by tau (the
// length scaling of full layers when `tau_on`). mode 1: RMS-normalise.
__global__ void pf_vec_kernel(float *x, int nvec, int vlen, const float *scale, float thr, int mode, int tau_on, int p0,
                              float log_alpha, float log_floor, float eps, long total) {
    const long wid = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= total) return;
    const int t = (int)(wid / nvec), v = (int)(wid % nvec);
    float *p = x + wid * vlen;
    float ss = 0.f;
    for (int i = lane; i < vlen; i += 32) {
        float a = p[i];
        if (mode == 0 && scale) a *= scale[v * vlen + i];
        ss += a * a;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float f;
    if (mode == 0) {
        float tau = 1.0f;
        if (tau_on) {
            float r = ((float)(p0 + t) + 1.0f) / log_floor;
            tau = 1.0f + log_alpha * logf(fmaxf(r, 1.0f));
        }
        f = fminf(thr / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
    } else {
        f = 1.0f / sqrtf(ss / (float)vlen + eps);
    }
    for (int i = lane; i < vlen; i += 32) {
        float a = p[i];
        if (mode == 0 && scale) a *= scale[v * vlen + i];
        p[i] = a * f;
    }
}

__global__ void pf_kv_put_f16_kernel(const float *k, const float *v, __half *dk, __half *dv, int n, int kv, long slot0,
                                     int cap) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n * kv) return;
    const int t = (int)(idx / kv), i = (int)(idx % kv);
    const long slot = (slot0 + t) % cap;
    dk[slot * kv + i] = __float2half_rn(k[idx]);
    dv[slot * kv + i] = __float2half_rn(v[idx]);
}

__device__ void pf_q4_pack(const float *x, unsigned char *blk, unsigned char *sc) {
    float amax = 0.f;
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
    const float d = amax / 7.0f;
    const float inv = d > 0.f ? 1.0f / d : 0.f;
    for (int j = 0; j < 16; j++) {
        int a = (int)roundf(x[2 * j] * inv), b = (int)roundf(x[2 * j + 1] * inv);
        a = min(max(a, -8), 7) + 8;
        b = min(max(b, -8), 7) + 8;
        blk[j] = (unsigned char)(a | (b << 4));
    }
    *reinterpret_cast<__half *>(sc) = __float2half_rn(d);
}

__device__ void pf_q8_pack(const float *x, unsigned char *blk, unsigned char *sc) {
    float amax = 0.f;
    for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
    const float d = amax / 127.0f;
    const float inv = d > 0.f ? 1.0f / d : 0.f;
    for (int j = 0; j < 32; j++) blk[j] = (unsigned char)(signed char)min(max((int)roundf(x[j] * inv), -127), 127);
    *reinterpret_cast<__half *>(sc) = __float2half_rn(d);
}

__global__ void pf_kv_put_q8_kernel(const float *k, const float *v, unsigned char *dk, unsigned char *dv, int n, int kv,
                                    long slot0, int cap) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = kv / 32;
    if (idx >= (long)n * nb) return;
    const int t = (int)(idx / nb), b = (int)(idx % nb);
    const long slot = (slot0 + t) % cap;
    const long off = slot * (long)(nb / 4) * LT_Q8H;
    pf_q8_pack(k + (long)t * kv + b * 32, dk + off + LT_Q8_DATA(b), dk + off + LT_Q8_SCALE(b));
    pf_q8_pack(v + (long)t * kv + b * 32, dv + off + LT_Q8_DATA(b), dv + off + LT_Q8_SCALE(b));
}

__global__ void pf_kv_put_q4_kernel(const float *k, const float *v, unsigned char *dk, unsigned char *dv, int n, int kv,
                                    long slot0, int cap) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = kv / 32;
    if (idx >= (long)n * nb) return;
    const int t = (int)(idx / nb), b = (int)(idx % nb);
    const long slot = (slot0 + t) % cap;
    const long off = slot * (long)nb * 18;
    pf_q4_pack(k + (long)t * kv + b * 32, dk + off + LT_Q4_DATA(b), dk + off + LT_Q4_SCALE(b));
    pf_q4_pack(v + (long)t * kv + b * 32, dv + off + LT_Q4_DATA(b), dv + off + LT_Q4_SCALE(b));
}


// --- Prefill attention on the tensor cores ---------------------------------------
//
// One block per (32 query rows, KV head), one warp per (16 rows, head of the
// group): scores `S = Q K^T` and the value product `P V` are `mma.sync
// m16n8k16` (fp16 in, f32 accumulate) over 64-key tiles staged in shared
// memory, with the online softmax of `loop_attn_kernel` (the sink is the
// initial zero-valued logit) and the relative bias added to every visible
// score from the 16-wide table. Same function as the scalar kernels; Q, P, K, V
// meet the tensor cores as fp16 (K and V are fp16 in the ring already).
// f16 rings only, group 3, d_rel 16, head_dim 128.
#define AM_QR 32
#define AM_KT 64
#define AM_LD 136

__device__ __forceinline__ void pf_mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
#if WG_SM75
    wg_mma1688(c, a[0], a[1], b0);
    wg_mma1688(c, a[2], a[3], b1);
    return;
#endif
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned pf_pack(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&v);
}

__global__ __launch_bounds__(192) void pf_attn_mma_kernel(const float *q, const float *r, const float *sink,
                                                          const __half *kc, const __half *vc, const float *table, int n,
                                                          int h, int kvh, int dr, int ext, int window, int cap,
                                                          int pos0, int first_kept, float scale, float *ctx, int q4) {
    __shared__ __align__(16) __half sK[AM_KT][AM_LD];
    __shared__ __align__(16) __half sV[AM_KT][AM_LD];
    __shared__ __align__(16) float sR[AM_QR][3][16];
    const int grp = 3;
    const int kh = blockIdx.y, t0 = blockIdx.x * AM_QR;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int rt = warp / grp, gi = warp % grp;
    const int hh = kh * grp + gi;
    const int rowA = t0 + rt * 16 + g, rowB = rowA + 8;
    const size_t kv = (size_t)kvh * 128;
    for (int i = tid; i < AM_QR * 3 * 16; i += blockDim.x) {
        int rr = i / 48, rem = i % 48, gg = rem >> 4, k = rem & 15;
        int t = t0 + rr;
        sR[rr][gg][k] = t < n ? r[((size_t)t * h + kh * grp + gg) * dr + k] : 0.0f;
    }
    unsigned qa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        const int c0 = ks * 16 + tig * 2;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int row = (j & 1) ? rowB : rowA, col = c0 + (j >> 1) * 8;
            float2 v = row < n ? *reinterpret_cast<const float2 *>(&q[((size_t)row * h + hh) * 128 + col]) : make_float2(0.f, 0.f);
            qa[ks][j] = pf_pack(v.x * scale, v.y * scale);
        }
    }
    float m[2], l[2];
    m[0] = rowA < n ? sink[(size_t)rowA * h + hh] : 0.f;
    m[1] = rowB < n ? sink[(size_t)rowB * h + hh] : 0.f;
    l[0] = l[1] = tig == 0 ? 1.0f : 0.0f;  // the sink's term, counted once per quad
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    const int rows_here = n - t0 < AM_QR ? n - t0 : AM_QR;
    const int pos_first = pos0 + t0, pos_last = pos0 + t0 + rows_here - 1;
    int klo = window > 0 ? pos_first + 1 - window : 0;
    if (klo < first_kept) klo = first_kept;
    if (klo < 0) klo = 0;
    for (int k0 = klo; k0 <= pos_last; k0 += AM_KT) {
        __syncthreads();
        for (int i = tid; i < AM_KT * 16; i += blockDim.x) {
            int key = i >> 4, c = i & 15;
            int p = k0 + key;
            uint4 kz = make_uint4(0, 0, 0, 0), vz = kz;
            if (p <= pos_last) {
                if (q4 == 2) {
                    // 8-bit ring: this thread's eight values are 8 bytes of block c >> 2.
                    const size_t row = (size_t)(p % cap) * (kvh * LT_Q8H);
                    const int bb = kh * 4 + (c >> 2);
                    const unsigned char *kb = (const unsigned char *)kc + row, *vb = (const unsigned char *)vc + row;
                    const float kd = loop_q8_scale(kb, bb), vd = loop_q8_scale(vb, bb);
                    const uint2 kw = *reinterpret_cast<const uint2 *>(kb + LT_Q8_DATA(bb) + (c & 3) * 8);
                    const uint2 vw = *reinterpret_cast<const uint2 *>(vb + LT_Q8_DATA(bb) + (c & 3) * 8);
                    const unsigned kww[2] = {kw.x, kw.y}, vww[2] = {vw.x, vw.y};
                    __half2 kh2[4], vh2[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const unsigned ku = kww[j >> 1] >> (16 * (j & 1)), vu = vww[j >> 1] >> (16 * (j & 1));
                        kh2[j] = __floats2half2_rn((float)(signed char)(ku & 255) * kd, (float)(signed char)((ku >> 8) & 255) * kd);
                        vh2[j] = __floats2half2_rn((float)(signed char)(vu & 255) * vd, (float)(signed char)((vu >> 8) & 255) * vd);
                    }
                    kz = *reinterpret_cast<uint4 *>(kh2);
                    vz = *reinterpret_cast<uint4 *>(vh2);
                } else if (q4) {
                    // 4-bit ring: 32-value blocks of 16 nibble bytes + f16 scale; this
                    // thread's eight values are four bytes of block c >> 2.
                    const size_t row = (size_t)(p % cap) * (kvh * 4 * LT_Q4B);
                    const int bb = kh * 4 + (c >> 2);
                    const unsigned char *kb = (const unsigned char *)kc + row, *vb = (const unsigned char *)vc + row;
                    const float kd = loop_q4_scale(kb, bb), vd = loop_q4_scale(vb, bb);
                    __half2 kh2[4], vh2[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int kx = kb[LT_Q4_DATA(bb) + (c & 3) * 4 + j], vx = vb[LT_Q4_DATA(bb) + (c & 3) * 4 + j];
                        kh2[j] = __floats2half2_rn(((kx & 15) - 8) * kd, ((kx >> 4) - 8) * kd);
                        vh2[j] = __floats2half2_rn(((vx & 15) - 8) * vd, ((vx >> 4) - 8) * vd);
                    }
                    kz = *reinterpret_cast<uint4 *>(kh2);
                    vz = *reinterpret_cast<uint4 *>(vh2);
                } else {
                    size_t row = (size_t)(p % cap) * kv + (size_t)kh * 128 + c * 8;
                    kz = *reinterpret_cast<const uint4 *>(kc + row);
                    vz = *reinterpret_cast<const uint4 *>(vc + row);
                }
            }
            *reinterpret_cast<uint4 *>(&sK[key][c * 8]) = kz;
            *reinterpret_cast<uint4 *>(&sV[key][c * 8]) = vz;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                unsigned b0 = *reinterpret_cast<const unsigned *>(&sK[nt * 8 + g][ks * 16 + tig * 2]);
                unsigned b1 = *reinterpret_cast<const unsigned *>(&sK[nt * 8 + g][ks * 16 + tig * 2 + 8]);
                pf_mma(s[nt], qa[ks], b0, b1);
            }
        }
        float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = (e < 2) ? rowA : rowB;
                const int key = k0 + nt * 8 + tig * 2 + (e & 1);
                const int pos = pos0 + row;
                float v = -INFINITY;
                int lo = window > 0 ? pos + 1 - window : 0;
                if (lo < klo) lo = klo;
                if (row < n && key <= pos && key >= lo) {
                    v = s[nt][e];
                    const int dist = pos - key;
                    if (dist < ext) {
                        const float4 *tb = reinterpret_cast<const float4 *>(table + (size_t)dist * dr);
                        const float4 *rb = reinterpret_cast<const float4 *>(&sR[row - t0][gi][0]);
                        float b = 0.f;
#pragma unroll
                        for (int k4 = 0; k4 < 4; k4++) {
                            float4 tv = tb[k4], rv = rb[k4];
                            b += rv.x * tv.x + rv.y * tv.y + rv.z * tv.z + rv.w * tv.w;
                        }
                        v += b;
                    }
                }
                s[nt][e] = v;
                tmax[e >> 1] = fmaxf(tmax[e >> 1], v);
            }
        }
        float cfac[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffu, tmax[j], 1));
            tmax[j] = fmaxf(tmax[j], __shfl_xor_sync(0xffffffffu, tmax[j], 2));
            const float mn = fmaxf(m[j], tmax[j]);
            cfac[j] = __expf(m[j] - mn);
            m[j] = mn;
            l[j] *= cfac[j];
        }
#pragma unroll
        for (int nd = 0; nd < 16; nd++) {
            o[nd][0] *= cfac[0];
            o[nd][1] *= cfac[0];
            o[nd][2] *= cfac[1];
            o[nd][3] *= cfac[1];
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float v = s[nt][e];
                const float pv = v == -INFINITY ? 0.0f : __expf(v - m[e >> 1]);
                s[nt][e] = pv;
                l[e >> 1] += pv;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            unsigned pa[4];
            pa[0] = pf_pack(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pf_pack(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pf_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pf_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            const int key = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int nd = 0; nd < 16; nd += 2) {
                const int dcol = nd * 8 + (lane >> 4) * 8;
                unsigned r0, r1, r2, r3;
                const unsigned addr = (unsigned)__cvta_generic_to_shared(&sV[key][dcol]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                             : "r"(addr));
                pf_mma(o[nd], pa, r0, r1);
                pf_mma(o[nd + 1], pa, r2, r3);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 1);
        l[j] += __shfl_xor_sync(0xffffffffu, l[j], 2);
    }
    const float inv0 = 1.0f / l[0], inv1 = 1.0f / l[1];
#pragma unroll
    for (int nd = 0; nd < 16; nd++) {
        const int col = nd * 8 + tig * 2;
        if (rowA < n) *reinterpret_cast<float2 *>(&ctx[((size_t)rowA * h + hh) * 128 + col]) = make_float2(o[nd][0] * inv0, o[nd][1] * inv0);
        if (rowB < n) *reinterpret_cast<float2 *>(&ctx[((size_t)rowB * h + hh) * 128 + col]) = make_float2(o[nd][2] * inv1, o[nd][3] * inv1);
    }
}

static int pf_attn_mma_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("WEAVER_LOOP_ATTN_MMA");
        on = !(e && e[0] == '0');
    }
    return on;
}

static __half *g_pf_xh = NULL;
static size_t c_pf_xh = 0;
static float *g_pf_xs = NULL;
static size_t c_pf_xs = 0;

extern "C" {

int wg_pf_mix(const float *const *srcs, int S, const float *qs, int nq, int normalize, int n, int d, float *out) {
    if (wg_streams() != 0 || S < 1 || S > PF_MAXSRC || nq < 1 || nq > 4) return -2;
    PfSrcs sr;
    for (int i = 0; i < PF_MAXSRC; i++) sr.p[i] = i < S ? srcs[i] : NULL;
    pf_mix_kernel<<<n, 256, 0, g_stream>>>(sr, S, qs, nq, normalize, n, d, out);
    return pf_rc();
}

int wg_pf_rms(const float *x, long ldx, float *out, long ldo, const float *w, int n, int d, float eps) {
    if (wg_streams() != 0) return -2;
    pf_rms_kernel<<<n, 256, 0, g_stream>>>(x, ldx, out, ldo, w, d, eps);
    return pf_rc();
}

int wg_pf_ctrl_tail(const float *dest, const float *msg, const float *g, const float *f, float *out, long cnt) {
    if (wg_streams() != 0) return -2;
    pf_ctrl_tail_kernel<<<(unsigned)((cnt + 255) / 256), 256, 0, g_stream>>>(dest, msg, g, f, out, cnt);
    return pf_rc();
}

int wg_pf_add(const float *a, const float *b, float *out, long cnt) {
    if (wg_streams() != 0) return -2;
    pf_add_kernel<<<(unsigned)((cnt + 255) / 256), 256, 0, g_stream>>>(a, b, out, cnt);
    return pf_rc();
}

int wg_pf_gate(float *ctx, const float *gate, long cnt) {
    if (wg_streams() != 0) return -2;
    pf_gate_kernel<<<(unsigned)((cnt + 255) / 256), 256, 0, g_stream>>>(ctx, gate, cnt);
    return pf_rc();
}

// `gen` NULL: static taps. `nh` receives the next history (W-1 rows).
int wg_pf_conv(const float *x, const float *hist, const float *w, const float *gen, int C, int W, int heads, int n,
               float *out, float *nh) {
    if (wg_streams() != 0) return -2;
    pf_conv_kernel<<<(unsigned)(((long)n * C + 255) / 256), 256, 0, g_stream>>>(x, hist, w, gen, C, W, heads, n, out);
    pf_hist_kernel<<<(unsigned)(((long)(W - 1) * C + 255) / 256), 256, 0, g_stream>>>(hist, x, n, C, W, nh);
    return pf_rc();
}

int wg_pf_vec(float *x, int n, int nvec, int vlen, const float *scale, float thr, int mode, int tau_on, int p0,
              float log_alpha, float log_floor, float eps) {
    if (wg_streams() != 0) return -2;
    long total = (long)n * nvec;
    pf_vec_kernel<<<(unsigned)((total * 32 + 255) / 256), 256, 0, g_stream>>>(x, nvec, vlen, scale, thr, mode, tau_on,
                                                                              p0, log_alpha, log_floor, eps, total);
    return pf_rc();
}

int wg_pf_kv_put(const float *k, const float *v, void *dk, void *dv, int n, int kv, long slot0, int cap, int q4) {
    if (wg_streams() != 0) return -2;
    if (q4 == 2) {
        long cnt = (long)n * (kv / 32);
        pf_kv_put_q8_kernel<<<(unsigned)((cnt + 127) / 128), 128, 0, g_stream>>>(k, v, (unsigned char *)dk,
                                                                                 (unsigned char *)dv, n, kv, slot0, cap);
    } else if (q4) {
        long cnt = (long)n * (kv / 32);
        pf_kv_put_q4_kernel<<<(unsigned)((cnt + 127) / 128), 128, 0, g_stream>>>(k, v, (unsigned char *)dk,
                                                                                 (unsigned char *)dv, n, kv, slot0, cap);
    } else {
        long cnt = (long)n * kv;
        pf_kv_put_f16_kernel<<<(unsigned)((cnt + 255) / 256), 256, 0, g_stream>>>(k, v, (__half *)dk, (__half *)dv, n,
                                                                                 kv, slot0, cap);
    }
    return pf_rc();
}

// fp16 copy of n x cols activations for the GEMMs that follow.
int wg_pf_xprep(const float *x, int n, int cols) {
    if (wg_streams() != 0 || n <= 0 || (cols & 31) != 0) return -2;
    if (loop_grow((void **)&g_pf_xh, &c_pf_xh, (size_t)n * cols * sizeof(__half)) ||
        loop_grow((void **)&g_pf_xs, &c_pf_xs, (size_t)n * sizeof(float)))
        return -3;
    wg_x_prep(n, x, g_pf_xh, g_pf_xs, cols);
    return pf_rc();
}

// out[n x rows] = W . x for the activations last given to wg_pf_xprep. kind 0:
// 4-bit weights (w, scales, log2group); kind 1: bf16 weights mirrored in VRAM.
int wg_pf_gemm(int kind, const void *w, const float *scales, int rows, int cols, int log2group, int n, float *out) {
    if (wg_streams() != 0 || !g_pf_xh || (cols & 31) != 0 || (size_t)n * rows > 0x7fffffffu) return -2;
    if (kind == 0) {
        const int group = 1 << log2group;
        if ((group & 31) != 0) return -2;
        wg_q4_gemm_launch(w, scales, g_pf_xh, g_pf_xs, out, NULL, rows, cols, n, (cols + group - 1) / group, log2group);
    } else {
        dim3 grid((unsigned)((rows + GM_BM - 1) / GM_BM), (unsigned)((n + GM_BN - 1) / GM_BN));
        wg_gemm_tc<false><<<grid, 128, 0, g_stream>>>(w, NULL, g_pf_xh, g_pf_xs, out, NULL, rows, cols, n, 0, 0);
    }
    return pf_rc();
}

// wg_loop_attn on device buffers: no copies in or out, no sync.
int wg_pf_attn(const float *q, const float *r, const float *sink, const void *kc, const void *vc, const float *table,
               int n, int h, int kvh, int hd, int dr, int ext, int window, int cap, int pos0, int first_kept,
               float scale, float *ctx, int q4) {
    if (hd != 128 || ext > LT_PROF || n <= 0 || h % kvh != 0) return -2;
    if (wg_streams() != 0) return -6;
    if (pf_attn_mma_on() && h / kvh == 3 && dr == 16 && n > 8) {
        dim3 grid((n + AM_QR - 1) / AM_QR, kvh);
        pf_attn_mma_kernel<<<grid, 192, 0, g_stream>>>(q, r, sink, (const __half *)kc, (const __half *)vc, table, n, h,
                                                       kvh, dr, ext, window, cap, pos0, first_kept, scale, ctx, q4);
        return pf_rc();
    }
    if (g_loop_attn_tiled && h / kvh <= 3 && dr <= 16 && (g_loop_attn_tiled == 1 || window > 0 || n <= 8)) {
        dim3 grid((n + LT_T_QR - 1) / LT_T_QR, kvh);
        loop_attn_tiled_kernel<<<grid, 256, 0, g_stream>>>(q, r, sink, (const __half *)kc, (const __half *)vc, table, n,
                                                           h, kvh, dr, ext, window, cap, pos0, first_kept, scale, ctx,
                                                           q4);
    } else {
        int jobs = n * h;
        loop_attn_kernel<<<(jobs + LT_AW - 1) / LT_AW, LT_AW * 32, 0, g_stream>>>(
            q, r, sink, (const __half *)kc, (const __half *)vc, table, n, h, kvh, dr, ext, window, cap, pos0,
            first_kept, scale, ctx, q4);
    }
    return pf_rc();
}

// wg_loop_rows_begin with the rows already on the card.
int wg_pf_moe_begin(const float *x_dev, int n, int d, int inter, int k, const int *x_index, const float *wts,
                    const int *asg) {
    size_t total = (size_t)n * k;
    g_loop_nrows = n;
    if (wg_reserve((size_t)n * d, (size_t)n * d) != 0) return -1;
    if (cudaMemcpyAsync(g_x, x_dev, (size_t)n * d * sizeof(float), cudaMemcpyDeviceToDevice, g_stream) != cudaSuccess)
        return -1;
    if (loop_grow((void **)&d_loop_idx, &c_loop_idx, total * sizeof(int)) ||
        loop_grow((void **)&d_loop_asg, &c_loop_asg, total * sizeof(int)) ||
        loop_grow((void **)&d_loop_wts, &c_loop_wts, total * sizeof(float)) ||
        loop_grow((void **)&d_loop_rgu, &c_loop_gu, total * 2 * inter * sizeof(float)) ||
        loop_grow((void **)&d_loop_ract, &c_loop_act, total * inter * sizeof(float)) ||
        loop_grow((void **)&d_loop_ry, &c_loop_y, total * d * sizeof(float)))
        return -1;
    if (cudaMemcpyAsync(d_loop_idx, x_index, total * sizeof(int), cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_loop_asg, asg, total * sizeof(int), cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_loop_wts, wts, total * sizeof(float), cudaMemcpyHostToDevice, g_stream) != cudaSuccess)
        return -1;
    if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
    g_loop_total = (int)total;
    return 0;
}

// The combine of wg_loop_rows_end, into a device buffer.
int wg_pf_moe_end(int n, int k, int d, float *out_dev) {
    loop_combine_kernel<<<(n * d + 255) / 256, 256, 0, g_stream>>>(n, k, d, d_loop_asg, d_loop_ry, out_dev);
    return pf_rc();
}

int wg_pf_copy(void *dst, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -2;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_stream) == cudaSuccess ? 0 : -1;
}
int wg_pf_h2d(void *dst, const void *host, size_t bytes) {
    if (wg_streams() != 0) return -2;
    return cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess ? 0 : -1;
}
int wg_pf_d2h(void *host, const void *src, size_t bytes) {
    if (wg_streams() != 0) return -2;
    if (cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
}
int wg_pf_sync(void) {
    if (wg_streams() != 0) return -2;
    return cudaStreamSynchronize(g_stream) == cudaSuccess ? 0 : -1;
}
void wg_pf_release(void) {
    cudaFree(g_pf_xh);
    cudaFree(g_pf_xs);
    g_pf_xh = NULL;
    g_pf_xs = NULL;
    c_pf_xh = c_pf_xs = 0;
}

}  // extern "C"
