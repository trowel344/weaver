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

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

static int wg_streams(void) {
    if (!g_stream && cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -1;
    }
    if (!g_copy && cudaStreamCreateWithFlags(&g_copy, cudaStreamNonBlocking) != cudaSuccess) {
        return -1;
    }
    return 0;
}

extern "C" {

int wg_count(void) { return 0; }

int wg_init(int device) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return -1;
    if (device >= n) device = 0;
    return (int)cudaSetDevice(device);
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

__device__ __forceinline__ float wg_nib(unsigned int w, int k) {
    return (float)((int)((w >> (4 * k)) & 0xFu) - 8);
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

// Reader threads land expert blobs on their own stream and wait for it: the
// caller signals "expert ready" only after the copy is complete.
int wg_copy_in(void *dst, const void *host, size_t bytes) {
    if (wg_streams() != 0) return -1;
    if (cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, g_copy) != cudaSuccess) {
        return -1;
    }
    return (int)cudaStreamSynchronize(g_copy);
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

int wg_gemv(const float *w, int rows, int cols, const float *x_host, float *out_host,
            const float *bias) {
    if (wg_begin(rows, cols, x_host) != 0) return -1;
    int grid = wg_grid(rows);
    if ((cols & 3) == 0) {
        wg_gemv_vec4<<<grid, 256, 0, g_stream>>>((const float4 *)w, (const float4 *)g_x, g_out, rows,
                                    cols >> 2);
    } else {
        wg_gemv_scalar<<<grid, 256, 0, g_stream>>>(w, g_x, g_out, rows, cols);
    }
    return wg_end(rows, out_host, bias);
}

int wg_gemv_bf16(const uint16_t *w, int rows, int cols, const float *x_host, float *out_host,
                 const float *bias) {
    if (wg_begin(rows, cols, x_host) != 0) return -1;
    int grid = wg_grid(rows);
    if ((cols & 7) == 0) {
        wg_gemv_bf16_vec8<<<grid, 256, 0, g_stream>>>((const uint4 *)w, (const float4 *)g_x, g_out, rows,
                                         cols >> 3);
    } else {
        wg_gemv_bf16_scalar<<<grid, 256, 0, g_stream>>>(w, g_x, g_out, rows, cols);
    }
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

int wg_gemv_q4(const uint8_t *w, const float *scales, int rows, int cols, int log2group,
               const float *x_host, float *out_host, const float *bias) {
    if (wg_begin(rows, cols, x_host) != 0) return -1;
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
                (const uint4 *)w, scales, (const float4 *)g_x, g_part, rows, cols, ngroups,
                log2group, sk);
            wg_reduce_sk<<<(rows + 255) / 256, 256, 0, g_stream>>>(g_part, g_out, rows, sk);
        } else if (wg_rows8_on() && (rows & (WG_ROWS8 - 1)) == 0) {
            wg_gemv_q4_rows8<<<wg_grid_rows8(rows), 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)g_x, g_out, rows, cols, ngroups,
                log2group);
        } else if (wg_vec32_on() || (rows & (WG_ROWS_PER_WARP - 1)) != 0) {
            wg_gemv_q4_vec32<<<wg_grid(rows), 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)g_x, g_out, rows, cols, ngroups,
                log2group);
        } else {
            wg_gemv_q4_rows4<<<wg_grid_rows4(rows), 256, 0, g_stream>>>(
                (const uint4 *)w, scales, (const float4 *)g_x, g_out, rows, cols, ngroups,
                log2group);
        }
    } else {
        wg_gemv_q4_scalar<<<wg_grid(rows), 256, 0, g_stream>>>(w, scales, g_x, g_out, rows, cols,
                                                             ngroups, log2group);
    }
    return wg_end(rows, out_host, bias);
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

__global__ void wg_attn_decode_kernel(const float *__restrict__ q, const float *__restrict__ kc,
                                      const float *__restrict__ vc, float *__restrict__ part,
                                      float *__restrict__ ml, int nh, int nkv, int group, int hd,
                                      int stride, int len, int chunk, float scale) {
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
        const float *kp = kc + (size_t)t * kstep + (size_t)kvh * hd;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + 32 * i;
            if (d < hd) s += qv[i] * kp[d];
        }
        // The tree reduce leaves the total in lane 0 only; every lane needs it,
        // or each lane tracks its own max/sum and the head comes out wrong.
        s = __shfl_sync(0xffffffffu, wg_warp_reduce(s), 0) * scale;
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn);
        const float p = __expf(s - mn);
        l = l * corr + p;
        const float *vp = vc + (size_t)t * kstep + (size_t)kvh * hd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + 32 * i;
            if (d < hd) acc[i] = acc[i] * corr + p * vp[d];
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

__global__ void wg_attn_combine_kernel(const float *__restrict__ part,
                                       const float *__restrict__ ml,
                                       const float *__restrict__ q, float *__restrict__ out,
                                       int nh, int hd, int stride, int nc, int gated) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    if (h >= nh) return;
    float top = __int_as_float(0xff800000);
    for (int c = 0; c < nc; ++c) top = fmaxf(top, ml[((size_t)h * nc + c) * 2]);
    float lsum = 0.0f;
    for (int c = 0; c < nc; ++c) {
        lsum += ml[((size_t)h * nc + c) * 2 + 1] * __expf(ml[((size_t)h * nc + c) * 2] - top);
    }
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const float w = __expf(ml[((size_t)h * nc + c) * 2] - top);
        const float *pa = part + ((size_t)h * nc + c) * hd;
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

// `kc`/`vc` are the layer's KV resident in VRAM (`[pos][nkv][hd]` f32); `q` and
// `out` are host rows and go through the pinned staging buffers.
int wg_attn_decode(const float *q_host, const void *kc, const void *vc, int len, int nh, int nkv,
                   int group, int hd, int stride, float scale, int gated, float *out_host) {
    if (len <= 0 || nh <= 0 || nkv <= 0 || group <= 0 || nh != nkv * group) return -2;
    if (hd <= 0 || hd > 256 || stride < hd || group > 32) return -2;
    if (wg_reserve((size_t)nh * (size_t)stride, (size_t)nh * (size_t)hd) != 0) return -1;
    int nchunks = (len + WG_ATTN_CHUNK - 1) / WG_ATTN_CHUNK;
    if (nchunks > 64) nchunks = 64;
    int chunk = (len + nchunks - 1) / nchunks;
    nchunks = (len + chunk - 1) / chunk;
    const size_t accs = (size_t)nh * (size_t)nchunks * (size_t)hd;
    if (wg_attn_reserve(accs + (size_t)nh * (size_t)nchunks * 2) != 0) return -1;
    float *part = g_attn_part;
    float *ml = g_attn_part + accs;

    const size_t qn = (size_t)nh * (size_t)stride;
    memcpy(h_x, q_host, qn * sizeof(float));
    if (cudaMemcpyAsync(g_x, h_x, qn * sizeof(float), cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess) {
        return -1;
    }
    dim3 grid((unsigned)nkv, (unsigned)nchunks);
    wg_attn_decode_kernel<<<grid, (unsigned)(32 * group), 0, g_stream>>>(
        g_x, (const float *)kc, (const float *)vc, part, ml, nh, nkv, group, hd, stride, len, chunk,
        scale);
    wg_attn_combine_kernel<<<(unsigned)nh, 32, 0, g_stream>>>(part, ml, g_x, g_out, nh, hd, stride,
                                                              nchunks, gated);
    return wg_finish((size_t)nh * (size_t)hd, out_host);
}

int wg_sync(void) { return (int)cudaDeviceSynchronize(); }

const char *wg_last_error(void) { return cudaGetErrorString(cudaGetLastError()); }

}  // extern "C"
