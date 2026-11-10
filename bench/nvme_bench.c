// nvme_bench.c — measure the real storage roofline for MoE expert streaming.
//
// Why this exists: expert paging lives or dies on 4-8 MiB block reads at depth.
// mmap+page-fault behavior (what llama.cpp does) and O_DIRECT+threads / io_uring
// behave completely differently, and the gap between QD1 and QD32 on consumer
// NVMe is often 5-8x. We need the actual curve for this drive before designing
// the tier.
//
// Build: g++ -O2 -pthread -o bench/nvme_bench bench/nvme_bench.c
//
// Usage:
//   nvme_bench rw   <file> <size_gb>                  write test file (O_DIRECT)
//   nvme_bench seq  <file> <block_kb> <threads> <secs>
//   nvme_bench rand <file> <block_kb> <threads> <secs>
//   nvme_bench fault<file> <block_kb> <threads> <secs>   (mmap page faults, MAP_RANDOM)
//   nvme_bench faultseq <file> <block_kb> <threads> <secs>(mmap, sequential access)

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>

static size_t   g_bs;
static double   g_secs;
static int      g_fd = -1;
static uint64_t g_blocks;
static volatile int g_stop;
static int      g_seq;
static char    *g_map;          // mmap base for fault mode
static int      g_fault_mode;
static int      g_cold;         // faultcold: fadvise(DONTNEED) before touch


typedef struct {
    uint64_t ops, bytes, lat_sum_ns, lat_max_ns;
    uint64_t *hist;             // 64 buckets, log2(ns)
    int      nhist;
} stats;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xr(uint64_t *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    return *s;
}

static void hist_add(stats *st, uint64_t ns) {
    if (!st->hist) return;
    int b = 63 - __builtin_clzll(ns ? ns : 1);
    if (b >= st->nhist) b = st->nhist - 1;
    st->hist[b]++;
}

static void* worker(void *arg) {
    stats *st = arg;
    uint64_t seed = 0x9E3779B97F4A7C15ull ^ (uint64_t)(uintptr_t)pthread_self();
    void *buf = NULL;
    if (!g_fault_mode) {
        if (posix_memalign(&buf, 4096, g_bs) != 0) return NULL;
    }
    uint64_t t_start = now_ns();
    uint64_t next = (uint64_t)(uintptr_t)pthread_self() % (g_blocks ? g_blocks : 1);
    volatile unsigned char sink = 0;

    while (!g_stop) {
        uint64_t b = g_seq ? (next++ % g_blocks) : (xr(&seed) % g_blocks);
        off_t off = (off_t)(b * (uint64_t)g_bs);
        uint64_t t0 = now_ns();
        ssize_t n;
        if (g_fault_mode) {
            if (g_cold) posix_fadvise(g_fd, off, (off_t)g_bs, POSIX_FADV_DONTNEED);
            sink ^= (unsigned char)g_map[off];      // one fault per block
            n = (ssize_t)g_bs;
        } else {
            n = pread(g_fd, buf, g_bs, off);
        }
        uint64_t el = now_ns() - t0;
        if (n == (ssize_t)g_bs) {
            st->ops++; st->bytes += g_bs;
            st->lat_sum_ns += el;
            if (el > st->lat_max_ns) st->lat_max_ns = el;
            hist_add(st, el);
        } else if (n < 0) {
            fprintf(stderr, "pread: %s (bs=%zu off=%lld)\n", strerror(errno), g_bs, (long long)off);
            break;
        }
        if (now_ns() - t_start > (uint64_t)(g_secs * 1e9)) break;
    }
    free(buf);
    return NULL;
}

static int make_file(const char *path, double gb) {
    int fd = open(path, O_CREAT | O_WRONLY | O_DIRECT | O_TRUNC, 0644);
    if (fd < 0) { perror("open(O_DIRECT|O_WRONLY)"); return 1; }
    size_t chunk = 8u << 20;
    void *buf;
    if (posix_memalign(&buf, 4096, chunk) != 0) return 1;
    memset(buf, 0xA5, chunk);
    uint64_t total = (uint64_t)(gb * (1ull << 30));
    uint64_t done = 0;
    uint64_t t0 = now_ns();
    while (done < total) {
        ssize_t n = write(fd, buf, chunk);
        if (n != (ssize_t)chunk) { perror("write"); close(fd); return 1; }
        done += chunk;
    }
    fsync(fd);
    double dt = (now_ns() - t0) / 1e9;
    printf("wrote %.2f GiB in %.2fs (%.2f GB/s)\n", gb, dt, gb * 1.073741824 / dt);
    close(fd);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
            "usage:\n"
            "  %s rw    <file> <size_gb>\n"
            "  %s seq   <file> <block_kb> <threads> <secs>\n"
            "  %s rand  <file> <block_kb> <threads> <secs>\n"
            "  %s fault <file> <block_kb> <threads> <secs>  (mmap, warm page cache)\n"
            "  %s faultcold <file> <block_kb> <threads> <secs> (mmap, fadvise-dropped)\n",
            argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    const char *path = argv[2];

    if (!strcmp(mode, "rw")) return make_file(path, argc > 3 ? atof(argv[3]) : 2.0);

    int threads = argc > 4 ? atoi(argv[4]) : 1;
    g_secs = argc > 5 ? atof(argv[5]) : 3.0;
    size_t bs = (argc > 3 ? (size_t)atoi(argv[3]) : 2048) * 1024;
    g_bs = bs;
    g_seq = !strcmp(mode, "seq") || !strcmp(mode, "faultseq");
    g_fault_mode = !strncmp(mode, "fault", 5);
    g_cold = !strcmp(mode, "faultcold");

    struct stat sb;
    if (stat(path, &sb) != 0) { perror("stat"); return 1; }
    g_blocks = (uint64_t)sb.st_size / bs;
    if (g_blocks == 0) { fprintf(stderr, "file smaller than block size\n"); return 1; }

    if (g_fault_mode) {
        g_fd = open(path, O_RDONLY);
        if (g_fd < 0) { perror("open"); return 1; }
        g_map = mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, g_fd, 0);
        if (g_map == MAP_FAILED) { perror("mmap"); return 1; }
        madvise(g_map, sb.st_size, g_seq ? MADV_SEQUENTIAL : MADV_RANDOM);
    } else {
        g_fd = open(path, O_RDONLY | O_DIRECT);
        if (g_fd < 0) { perror("open(O_DIRECT)"); return 1; }
    }

    pthread_t th[256];
    stats st[256];
    memset(st, 0, sizeof(st));
    for (int i = 0; i < threads; i++) {
        st[i].nhist = 64;
        st[i].hist = calloc(64, sizeof(uint64_t));
        pthread_create(&th[i], NULL, worker, &st[i]);
    }
    sleep((unsigned)g_secs);
    g_stop = 1;
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);

    uint64_t ops = 0, bytes = 0, lat = 0, mx = 0, hist[64];
    memset(hist, 0, sizeof(hist));
    for (int i = 0; i < threads; i++) {
        ops += st[i].ops; bytes += st[i].bytes;
        lat += st[i].lat_sum_ns; if (st[i].lat_max_ns > mx) mx = st[i].lat_max_ns;
        for (int j = 0; j < 64; j++) hist[j] += st[i].hist[j];
        free(st[i].hist);
    }
    double dt = g_secs;
    double gbs = (double)bytes / dt / 1e9;
    double iops = (double)ops / dt;
    double mean_us = ops ? (double)lat / ops / 1000.0 : 0;
    // p50 / p99 from the log2 histogram
    uint64_t acc = 0, p50 = 0, p99 = 0;
    for (int j = 0; j < 64; j++) {
        acc += hist[j];
        if (!p50 && acc >= ops * 0.50) p50 = 1ull << j;
        if (!p99 && acc >= ops * 0.99) { p99 = 1ull << j; break; }
    }
    printf("%-9s bs=%-5zu KB thr=%-3d  %8.2f GB/s  %9.0f ops/s  mean=%7.2f ms  p50=%6.2f  p99=%7.2f ms  max=%7.1f ms\n",
           mode, bs / 1024, threads, gbs, iops, mean_us / 1000.0,
           p50 / 1e6, p99 / 1e6, mx / 1e6);
    return 0;
}
