// pipeline.cu — does storage-to-VRAM streaming actually overlap?
//
// Two questions:
//  h2d   : pinned vs pageable host memory for the NVMe->VRAM bounce. If pageable
//          is much slower, the pinned arena is mandatory (and it is unswappable,
//          which matters on a 15 GiB box that already has swap in use).
//  pipe  : run O_DIRECT reads and cudaMemcpyAsync H2D concurrently across N slots
//          and measure composite GB/s landing in VRAM, vs the 6.2 GB/s O_DIRECT
//          ceiling measured separately. If pipe ~= disk ceiling, the overlap works
//          and the expert tier can run at drive speed; if it is much lower, the
//          bounce buffer is serializing and we need more staging slots.
//
// Build: nvcc -O2 -arch=sm_89 -o bench/pipeline bench/pipeline.cu
// Run:   ./bench/pipeline h2d 64 20
//        ./bench/pipeline pipe bench/test.bin 2048 8 4

#define _GNU_SOURCE
#include <cuda_runtime.h>
#include <cstdio>
#include <stdint.h>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>
#include <sys/stat.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static size_t   g_bs;
static int      g_fd = -1;
static uint64_t g_blocks;
static volatile int g_stop;

typedef struct {
    int id;
    cudaStream_t s;
    void *h;      // pinned host slot
    void *d;      // device slot
    uint64_t bytes;
} slot;

static void *pipe_worker(void *arg) {
    slot *sl = (slot *)arg;
    uint64_t seed = 0x9E3779B97F4A7C15ull ^ (uint64_t)(uintptr_t)pthread_self() ^ (uint64_t)sl->id;
    while (!g_stop) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        off_t off = (off_t)((seed % g_blocks) * (uint64_t)g_bs);
        ssize_t n = pread(g_fd, sl->h, g_bs, off);
        if (n != (ssize_t)g_bs) {
            if (n < 0) fprintf(stderr, "pread: %s\n", strerror(errno));
            break;
        }
        CK(cudaMemcpyAsync(sl->d, sl->h, g_bs, cudaMemcpyHostToDevice, sl->s));
        CK(cudaStreamSynchronize(sl->s));
        sl->bytes += g_bs;
    }
    return NULL;
}

static int mode_h2d(int mb, int iters) {
    size_t sz = (size_t)mb << 20;
    void *h_page = malloc(sz);
    void *h_pin = NULL, *d = NULL;
    memset(h_page, 0x5A, sz);
    CK(cudaMallocHost(&h_pin, sz));
    memset(h_pin, 0x5A, sz);
    CK(cudaMalloc(&d, sz));

    // warm up TLB / driver paths
    CK(cudaMemcpy(d, h_pin, sz, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    double t0 = now_s();
    for (int i = 0; i < iters; i++) CK(cudaMemcpy(d, h_page, sz, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    double t_page = now_s() - t0;

    t0 = now_s();
    for (int i = 0; i < iters; i++) CK(cudaMemcpy(d, h_pin, sz, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    double t_pin = now_s() - t0;

    printf("H2D %d MiB x %d:\n", mb, iters);
    printf("  pageable : %7.2f GB/s\n", (double)sz * iters / t_page / 1e9);
    printf("  pinned   : %7.2f GB/s\n", (double)sz * iters / t_pin / 1e9);

    cudaFreeHost(h_pin); cudaFree(d); free(h_page);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s h2d <mb> <iters>\n       %s pipe <file> <block_kb> <slots> <secs>\n",
                argv[0], argv[0]);
        return 2;
    }
    if (!strcmp(argv[1], "h2d")) {
        return mode_h2d(argc > 2 ? atoi(argv[2]) : 64, argc > 3 ? atoi(argv[3]) : 20);
    }
    if (strcmp(argv[1], "pipe")) { fprintf(stderr, "unknown mode %s\n", argv[1]); return 2; }

    const char *path = argv[2];
    g_bs = (size_t)atoi(argv[3]) * 1024;
    int slots = atoi(argv[4]);
    double secs = atof(argv[5]);

    struct stat sb;
    if (stat(path, &sb) != 0) { perror("stat"); return 1; }
    g_blocks = (uint64_t)sb.st_size / g_bs;
    g_fd = open(path, O_RDONLY | O_DIRECT);
    if (g_fd < 0) { perror("open(O_DIRECT)"); return 1; }

    slot *sl = (slot *)calloc(slots, sizeof(slot));
    pthread_t *th = (pthread_t *)calloc(slots, sizeof(pthread_t));
    for (int i = 0; i < slots; i++) {
        sl[i].id = i;
        CK(cudaStreamCreate(&sl[i].s));
        CK(cudaMallocHost(&sl[i].h, g_bs));
        CK(cudaMalloc(&sl[i].d, g_bs));
    }

    double t0 = now_s();
    for (int i = 0; i < slots; i++) pthread_create(&th[i], NULL, pipe_worker, &sl[i]);
    sleep((unsigned)secs);
    g_stop = 1;
    for (int i = 0; i < slots; i++) pthread_join(th[i], NULL);
    double dt = now_s() - t0;

    uint64_t bytes = 0;
    for (int i = 0; i < slots; i++) bytes += sl[i].bytes;

    printf("pipe bs=%zu KB slots=%d: %6.2f GB/s into VRAM (%llu MB in %.2fs)\n",
           g_bs / 1024, slots, (double)bytes / dt / 1e9,
           (unsigned long long)(bytes >> 20), dt);

    for (int i = 0; i < slots; i++) { cudaFreeHost(sl[i].h); cudaFree(sl[i].d); cudaStreamDestroy(sl[i].s); }
    free(sl); free(th); close(g_fd);
    return 0;
}
