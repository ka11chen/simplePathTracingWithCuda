// Minimal standalone reproducer for the NVIDIA sm_90 (H100) ptxas -O2/-O3 bug:
// ptxas hoists a kernel-parameter loop bound (`count`) into a warp-uniform register
// (e.g. UR8) before a multi-exit divergent loop, then reuses that SAME UR register
// in the post-loop epilogue (for 64-bit output pointers) WITHOUT reconverging the
// warp first. Under Independent Thread Scheduling, lanes that exit the loop early
// execute the epilogue and overwrite UR with a GPU pointer, causing lanes still in
// the loop to read past the end of `items[0..count-1]`.
//
// Test on H100:
//   nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 repro.cu -o repro_O3
//   compute-sanitizer --tool memcheck ./repro_O3

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                       \
                    cudaGetErrorString(err__));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

struct Item {
    float x, y, z, r;
    int kind, offset;
}; // 24 bytes (same size as GpuLightSource)

struct Params {
    const Item *items;
    int count;             // = 4
    const int *countPtr;   // 32 copies of count for -DUSE_FIX
    const float *table;
    int tableLen;
    double *out0;
    double *out1;
    double *out2;
    double *out3;
    double *out4;
    double *out5;
    unsigned long long *outCnt;
};

__device__ __forceinline__ float runLoop(const Params &p, int lane, int tid, int maxSteps,
                                         int count) {
    float x = (float)(tid & 63) * 0.01f + 0.1f;
    float acc = 0.0f;

#pragma unroll 1
    for (int step = 0; step < maxSteps; step++) {
        // Inner loop over p.items[0..count-1] using precise IEEE sqrtf & division
        float best = 1e30f;
        int bestIdx = -1;
#pragma unroll 1
        for (int i = 0; i < count; i++) {
            const Item it = p.items[i]; // Faults at i == 4 when UR holding count is clobbered
            float d = it.x * x + it.y + it.z * (float)step;
            float disc = d * d + it.r * it.r;
            float s = sqrtf(disc);
            float q = (d >= 0.0f) ? (-d - s) : (-d + s);
            float t = (q != 0.0f) ? (it.r / q) : 1e30f;
            float u = fabsf(t) / (sqrtf(t * t + 1.0f) + 1e-6f);
            if (u < best) {
                best = u;
                bestIdx = i;
            }
        }

        // Multiple divergent exit paths out of the loop (mirrors tracePath):
        //   - lanes 0..9  return early on step 0
        //   - lanes 10..21 break early on step 1 -> immediately run epilogue!
        //   - lanes 22..31 stay in the loop for all `maxSteps` iterations
        if (lane < 10 && step == 0) return 0.0f;
        if (lane < 22 && step == 1) {
            acc += best;
            break;
        }
        if (bestIdx < 0) return 0.0f;

        // Extra divergent work for remaining lanes to encourage warp-scheduler switch
        if ((lane & 1) == 0) {
            x = sinf(x + best) * 0.5f + 0.5f;
        } else {
            x = expf(-0.01f * best) * (x + 0.1f);
        }
        acc += best * (float)(bestIdx + 1);
    }
    return acc;
}

__global__ __launch_bounds__(128) void reproKernel(Params p, int n, int maxSteps) {
    const unsigned int lane =
        (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31U;
#ifdef USE_FIX
    const int count = ((const volatile int *)p.countPtr)[lane];
    const int steps = maxSteps + (count - p.count);
#else
    const int count = p.count;
    const int steps = maxSteps;
#endif
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n) return;

    float res = runLoop(p, (int)lane, tid, steps, count);
    if (!isfinite(res)) return;

    // Epilogue with null-check + multiple 64-bit output pointer loads from c[0x0],
    // forcing ptxas to reuse the loop's UR register (e.g., UR8) via ULDC.64.
    float w = 1.0f;
    if (p.table != nullptr && p.tableLen > 1) {
        w = p.table[tid & (p.tableLen - 1)];
    }
    double v = (double)(res * w);
    int idx = tid & 1023;
    atomicAdd(&p.out0[idx], v * 0.5);
    atomicAdd(&p.out1[idx], v * 0.7);
    atomicAdd(&p.out2[idx], v * 0.9);
    atomicAdd(&p.out3[idx], v * 1.1);
    atomicAdd(&p.out4[idx], v * 1.3);
    atomicAdd(&p.out5[idx], v * 1.5);
    atomicAdd(&p.outCnt[idx], 1ULL);
}

int main() {
    const int N = 65536;
    const int OUT_N = 1024;
    std::vector<Item> h_items = {
        {-1.5f, 1.5f, -0.2f, 0.8f, 0, 0},
        {1.5f, 1.5f, -0.2f, 0.8f, 1, 8},
        {0.0f, -1.5f, -0.3f, 1.0f, 0, 16},
        {0.0f, 0.5f, -0.1f, 0.5f, 1, 24},
    };
    std::vector<int> h_count(32, (int)h_items.size());
    std::vector<float> h_table(64, 1.25f);

    Item *d_items = nullptr;
    int *d_count = nullptr;
    float *d_table = nullptr;
    double *d_out[6] = {};
    unsigned long long *d_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_items, h_items.size() * sizeof(Item)));
    CUDA_CHECK(cudaMalloc(&d_count, h_count.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_table, h_table.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_items, h_items.data(), h_items.size() * sizeof(Item),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_count, h_count.data(), h_count.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    for (int k = 0; k < 6; k++) {
        CUDA_CHECK(cudaMalloc(&d_out[k], OUT_N * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_out[k], 0, OUT_N * sizeof(double)));
    }
    CUDA_CHECK(cudaMalloc(&d_cnt, OUT_N * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_cnt, 0, OUT_N * sizeof(unsigned long long)));

    Params p{d_items, (int)h_items.size(), d_count, d_table, (int)h_table.size(),
             d_out[0], d_out[1], d_out[2], d_out[3], d_out[4], d_out[5], d_cnt};

    reproKernel<<<N / 128, 128>>>(p, N, 64);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> h_out(OUT_N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out[0], OUT_N * sizeof(double), cudaMemcpyDeviceToHost));
    double sum = 0.0;
    for (double v : h_out) sum += v;
    printf("DONE checksum=%.6f\n", sum);

    cudaFree(d_items);
    cudaFree(d_count);
    cudaFree(d_table);
    for (int k = 0; k < 6; k++) cudaFree(d_out[k]);
    cudaFree(d_cnt);
    return 0;
}
