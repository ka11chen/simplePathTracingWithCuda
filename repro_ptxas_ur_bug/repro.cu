// Minimal self-contained single-file CUDA reproducer (~140 lines, zero dependencies).
// Reproduces deterministic OOB global read in a 4-element loop on NVIDIA H100 (sm_90)
// caused by threads escaping an outer convergence barrier and clobbering a uniform
// register (UR) holding the loop bound `nLights = 4`.
//
// Build & verify:
//   nvcc -O3 -arch=sm_90 -std=c++17 repro.cu -o repro -lcuda
//   compute-sanitizer --tool memcheck ./repro               # FAILS (OOB read at lights[4])
//   nvcc -O3 -Xptxas -O0 -arch=sm_90 -std=c++17 repro.cu -o repro_O0 -lcuda
//   compute-sanitizer --tool memcheck ./repro_O0            # PASSES (0 errors)
//   nvcc -O3 -DUSE_FIX=1 -arch=sm_90 -std=c++17 repro.cu -o repro_fix -lcuda
//   compute-sanitizer --tool memcheck ./repro_fix           # PASSES (0 errors)
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef USE_FIX
#define USE_FIX 0
#endif

#ifndef WITH_B1_NEE
#define WITH_B1_NEE 1
#endif

struct Light {
    float x, y, z, r;
    int kind, pad;
};

struct Node {
    unsigned int hitMask;
    int left, right;
    int primOffset, primCount;
};

struct Params {
    const Node *nodes;
    const int *objIdx;
    int root;
    const Light *lights;
    int lightCount;
    const float *table;
    int tableCount;
};

__device__ __forceinline__ bool anyHitObj(int objIdx, int lane) {
    static const unsigned int kOccMask[8] = {
        0x00000000U, 0x00000000U, 0x00000400U, 0x00020088U,
        0x01000000U, 0x02040000U, 0x04000002U, 0x00000000U
    };
    return ((kOccMask[objIdx & 7] >> lane) & 1U) != 0U;
}

__device__ __forceinline__ bool visibilityTest(const Params &p, int lane, int bounce) {
#if USE_FIX
    bool occluded = false;
#endif
    if (p.root >= 0) {
        int stack[32];
        int sp = 0;
        stack[sp++] = p.root;
        while (sp > 0) {
            const Node node = p.nodes[stack[--sp]];
            unsigned int mask = (bounce == 1) ? ((node.primOffset == 3 || node.left == 1 || node.left == 2) ? 0xFFFFFFFFU : 0U)
                                              : node.hitMask;
            if (((mask >> lane) & 1U) == 0U) continue;
            if (node.primCount > 0) {
#pragma unroll 1
                for (int i = 0; i < node.primCount; i++) {
                    int oi = p.objIdx[node.primOffset + i];
#if USE_FIX
                    if (anyHitObj(oi, lane)) { occluded = true; break; }
#else
                    if (anyHitObj(oi, lane)) return false;
#endif
                }
            } else if (sp + 2 <= 32) {
                stack[sp++] = node.left;
                stack[sp++] = node.right;
            }
#if USE_FIX
            if (occluded) break;
#endif
        }
    }
#if USE_FIX
    return !occluded;
#else
    return true;
#endif
}

__global__ __launch_bounds__(128) void reproKernel(
    Params p, int maxDepth, double *outX, double *outY, double *outZ, unsigned long long *counts) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || blockIdx.z != 0 || threadIdx.z != 1) return;

    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    float acc = 0.0f;
    int loopLim = (maxDepth < 4) ? maxDepth : 4;

#pragma unroll 1
    for (int b = 0; b < loopLim; b++) {
        // 4-element loop: faults at lights[4] if uniform register holding p.lightCount is clobbered > 4
        const int nLights = p.lightCount;
        const Light *lights = p.lights;
        if (nLights > 0 && lights != nullptr) {
#pragma unroll 1
            for (int i = 0; i < nLights; i++) {
                Light ls = lights[i];
                float d = (ls.x - (float)lane) * (ls.x - (float)lane) + ls.y * ls.y + ls.z * ls.z;
                if (d > 1e-4f && d < ls.r * ls.r + 1e6f) {
                    acc += ls.r / (d + 1.0f);
                }
            }
        }

        // Exact bounce 0..3 early exits (5 lanes: 15 at b1; 0,16,22,23 at b2)
        if (b == 1 && lane == 15) break;
        if (b == 2 && (lane == 0 || lane == 16 || lane == 22 || lane == 23)) break;
        if (b == 3 && ((0x0600008eU >> lane) & 1U)) break;

        // Exact NEE active masks (b1: {2,22,23,25}, b2: {1,2,3,7,10,17,18,24,25,26})
        bool doNEE = false;
#if WITH_B1_NEE
        if (b == 1 && ((0x02c00004U >> lane) & 1U)) doNEE = true;
#endif
        if (b == 2 && ((0x0706048eU >> lane) & 1U)) doNEE = true;

        if (doNEE) {
            if (visibilityTest(p, lane, b)) {
                acc += 0.25f;
            }
        }
    }

    if (!isfinite(acc)) return;
    float w = (p.table != nullptr && p.tableCount > 0) ? p.table[lane % p.tableCount] : 0.0f;
    atomicAdd(&outX[lane], (double)(acc * w));
    atomicAdd(&outY[lane], (double)(acc * w));
    atomicAdd(&outZ[lane], (double)(acc * w));
    atomicAdd(&counts[lane], 1ULL);
}

static void *allocVmmPos(size_t bytes, unsigned long long hint) {
    cuInit(0);
    CUdevice dev = 0;
    cuDeviceGet(&dev, 0);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    size_t sz = ((bytes + 0x100 + gran - 1) / gran) * gran;
    CUdeviceptr va = 0;
    cuMemAddressReserve(&va, sz, gran, (CUdeviceptr)hint, 0);
    CUmemGenericAllocationHandle h = 0;
    cuMemCreate(&h, sz, &prop, 0);
    cuMemMap(va, sz, 0, h, 0);
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = dev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(va, sz, &acc, 1);
    return (void *)(va + 0x100); // guaranteed lo32 = 0x100 = 256 > 4 (signed positive)
}

int main() {
    // Exact 9-node TLAS hitMasks for bounce 2 from true_occ:
    //   n6: {1,2,3,7,17,18,24,25} = 0x0306008e
    //   n8: {2,18,24,25}          = 0x03040004
    //   n3: {1,10,26}             = 0x04000402 (lane 2 misses n3 -> RET_TRUE)
    Node h_nodes[9] = {
        /*0*/ {0xFFFFFFFFU, 1, 6, 0, 0},
        /*1*/ {0xFFFFFFFFU, 2, 5, 0, 0},
        /*2*/ {0xFFFFFFFFU, 3, 4, 0, 0},
        /*3*/ {0x04000402U, -1, -1, 0, 2}, // leaf: obj6, obj2
        /*4*/ {0xFFFFFFFFU, -1, -1, 2, 1}, // leaf: obj1
        /*5*/ {0x00000000U, -1, -1, 3, 1}, // leaf: obj0 (miss on b2)
        /*6*/ {0x0306008eU, 7, 8, 0, 0},
        /*7*/ {0xFFFFFFFFU, -1, -1, 4, 2}, // leaf: obj7, obj3
        /*8*/ {0x03040004U, -1, -1, 6, 2}, // leaf: obj5, obj4
    };
    int h_objIdx[8] = {6, 2, 1, 0, 7, 3, 5, 4};
    Light h_lights[4] = {
        {0.f, 480.f, -192.f, 72.f, 1, -1},
        {360.f, 240.f, -462.f, 18.f, 2, -1},
        {720.f, 480.f, -192.f, 72.f, 0, 0},
        {0.f, 480.f, 0.f, 180.f, 2, -1},
    };
    float h_table[32];
    for (int i = 0; i < 32; i++) h_table[i] = 0.5f;

    Node *d_nodes = nullptr;
    int *d_objIdx = nullptr;
    Light *d_lights = nullptr;
    cudaMalloc(&d_nodes, sizeof(h_nodes));
    cudaMalloc(&d_objIdx, sizeof(h_objIdx));
    cudaMalloc(&d_lights, sizeof(h_lights));
    cudaMemcpy(d_nodes, h_nodes, sizeof(h_nodes), cudaMemcpyHostToDevice);
    cudaMemcpy(d_objIdx, h_objIdx, sizeof(h_objIdx), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lights, h_lights, sizeof(h_lights), cudaMemcpyHostToDevice);

    float *d_table = (float *)allocVmmPos(sizeof(h_table), 0x0000700000000000ULL);
    double *d_x = (double *)allocVmmPos(32 * sizeof(double), 0x0000700001000000ULL);
    double *d_y = (double *)allocVmmPos(32 * sizeof(double), 0x0000700002000000ULL);
    double *d_z = (double *)allocVmmPos(32 * sizeof(double), 0x0000700003000000ULL);
    unsigned long long *d_c = (unsigned long long *)allocVmmPos(32 * sizeof(unsigned long long), 0x0000700004000000ULL);
    cudaMemcpy(d_table, h_table, sizeof(h_table), cudaMemcpyHostToDevice);
    cudaMemset(d_x, 0, 32 * sizeof(double));
    cudaMemset(d_y, 0, 32 * sizeof(double));
    cudaMemset(d_z, 0, 32 * sizeof(double));
    cudaMemset(d_c, 0, 32 * sizeof(unsigned long long));

    Params p{d_nodes, d_objIdx, 0, d_lights, 4, d_table, 32};
    reproKernel<<<dim3(1, 1, 1), dim3(8, 4, 4)>>>(p, 32, d_x, d_y, d_z, d_c);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("OK USE_FIX=%d WITH_B1_NEE=%d\n", USE_FIX, WITH_B1_NEE);
    return 0;
}
