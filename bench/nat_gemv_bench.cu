// Microbench for the native expert GEMV kernels.
//   nvcc -O3 -arch=sm_89 bench/nat_gemv_bench.cu -o nat_gemv_bench
// Includes the engine's .cu so it times the shipping kernels. Random bytes stand in
// for weights (timing only; correctness is the native tests' job). A pool of
// distinct expert sets is cycled so the L2 never holds the weights.
#include "weaver_gpu.cu"
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void bw_kernel(const uint4 *p, size_t n, float *out) {
    uint32_t a = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = __ldcs(p + i); a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x12345678u) out[0] = 1.0f;
}

int main() {
    {   // streaming-read ceiling
        const size_t bytes = 256u << 20;
        uint4 *buf; float *o; cudaMalloc(&buf, bytes); cudaMalloc(&o, 4); cudaMemset(buf, 1, bytes);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int w = 0; w < 2; w++) bw_kernel<<<24 * 8, 256>>>(buf, bytes / 16, o);
        cudaEventRecord(a);
        for (int r = 0; r < 5; r++) bw_kernel<<<24 * 8, 256>>>(buf, bytes / 16, o);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); ms /= 5;
        printf("ty  0 bw : %7.1f us for %.0f MB, %6.1f GB/s\n", ms * 1000, bytes / 1e6, bytes / ms / 1e6);
        cudaFree(buf); cudaFree(o);
    }
    const int D = 2304, INTER = 1152, N = 8, SETS = 16;
    const int types[][3] = {{19, 0, 1}, {16, 0, 1}, {17, 0, 1}, {22, 0, 1}, {42, 1, 1}, {40, 1, 1}, {16, 0, 2}, {16, 0, 4}, {16, 0, 8}, {16, 0, 16}};
    for (const auto &tt : types) {
        const int ty = tt[0], w2 = tt[1];
        const int rows = (w2 ? D : 2 * INTER) / tt[2], cols = w2 ? INTER : D;
        const size_t rb = (size_t)(cols / NAT_BE(ty)) * NAT_BB(ty), eb = rb * rows;
        uint8_t *pool;
        if (cudaMalloc(&pool, eb * N * SETS) != cudaSuccess) { printf("oom\n"); return 1; }
        std::vector<uint8_t> h(eb * N * SETS);
        unsigned s = 12345;
        for (auto &b : h) { s = s * 1664525u + 1013904223u; b = (uint8_t)(s >> 24); }
        cudaMemcpy(pool, h.data(), h.size(), cudaMemcpyHostToDevice);
        float *x, *out;
        cudaMalloc(&x, N * 2304 * 4);
        cudaMalloc(&out, N * 2304 * 4);
        std::vector<float> hx(N * 2304);
        for (size_t i = 0; i < hx.size(); i++) hx[i] = 0.001f * (float)((i * 7) % 13 - 6);
        cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        static WgLoopExpert tabs[SETS][8];
        WgLoopExpert *dtab;
        cudaMalloc(&dtab, sizeof(tabs));
        for (int k = 0; k < SETS; k++)
            for (int e = 0; e < N; e++) {
                memset(&tabs[k][e], 0, sizeof(WgLoopExpert));
                tabs[k][e].p13 = tabs[k][e].p2 = pool + (size_t)(k * N + e) * eb;
                tabs[k][e].o13 = tabs[k][e].o2 = 1;
            }
        cudaMemcpy(dtab, tabs, sizeof(tabs), cudaMemcpyHostToDevice);
        wg_streams();
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int k = 0; k < SETS; k++) nat_gemv(ty, N, dtab + k * N, w2, rows, cols, x, 0, out);
        cudaEventRecord(a, g_stream);
        const int reps = 3;
        for (int r = 0; r < reps; r++)
            for (int k = 0; k < SETS; k++) nat_gemv(ty, N, dtab + k * N, w2, rows, cols, x, 0, out);
        cudaEventRecord(b, g_stream);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        ms /= reps * SETS;
        // checksum of the output so a "faster" kernel cannot be a no-op
        std::vector<float> ho(rows * N);
        cudaMemcpy(ho.data(), out, ho.size() * 4, cudaMemcpyDeviceToHost);
        double cs = 0;
        for (float f : ho) cs += std::isfinite(f) ? f : 0;
        printf("ty %2d%s %s: %7.1f us / 8 experts, %.2f MB, %6.1f GB/s  err=%s cs=%.6g\n", ty, tt[2] > 1 ? (tt[2] == 2 ? "/2" : tt[2] == 4 ? "/4" : tt[2] == 8 ? "/8" : "/16") : "  ", w2 ? "w2 " : "w13",
               ms * 1000, eb * N / 1e6, eb * N / ms / 1e6, cudaGetErrorString(cudaGetLastError()), cs);
        cudaFree(pool); cudaFree(x); cudaFree(out); cudaFree(dtab);
    }
    return 0;
}
