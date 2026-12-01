// Standalone minimal reproducer v5: exact 9-node TLAS traversal trace from block (43,97,5)
// warp z=1 bounce 2 (where iter 2 empties B_if via BREAK B_if; BREAK B_while on i=0 & i=1
// while 7 lanes wait at BSYNC B_while, and iter 3/8 mix RET_FALSE on i=0, i=1, and RET_TRUE).
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef USE_EARLY_RET
#define USE_EARLY_RET 1
#endif

struct MiniLight {
    float x, y, z, r;
    float pad1, pad2; // 24 bytes
};

struct MiniNode {
    int left, right;
    int primOffset, primCount;
    unsigned int hitMask; // bitmask of lanes whose AABB test hits this node
};

struct MiniScene {
    const MiniLight *lights;
    int lightCount;
    const MiniNode *tlasNodes;
    int tlasRoot;
    const int *tlasObjIdx;
    const int *blasData;
    const float *table;
    int tableSize;
};

__device__ __forceinline__ bool intersectMiniPrim(const MiniScene &sc, int objIdx, int lane, int bounce) {
    // Exact bounce-2 occlusion table matching trace_vis on block (43,97,5) warp z=1:
    // obj5 hits lanes 2, 18; obj4 hits lane 24; obj3 hits lane 17; obj6 hits lanes 3, 10, 26; obj2 hits lane 7
    int kind = sc.blasData[objIdx & 7];
    if (kind == 0) {
        int mask = sc.blasData[8 + (objIdx & 7)];
        if (bounce != 2) return false;
        return ((mask >> lane) & 1) != 0;
    } else if (kind == 1) {
        int mask = sc.blasData[8 + (objIdx & 7)];
        if (bounce != 2) return false;
        return ((mask >> lane) & 1) != 0;
    } else {
        int edges = 3 + (kind & 1);
        float sum = 0.0f;
#pragma unroll 1
        for (int e = 0; e < edges; e++) {
            float ev = sc.table[(objIdx + e + lane) & 15];
            if (ev < 0.01f) return false;
            sum += ev;
        }
        int mask = sc.blasData[8 + (objIdx & 7)];
        return (sum > 0.0f) && (bounce == 2) && (((mask >> lane) & 1) != 0);
    }
}

__device__ __forceinline__ bool innerBlas(const MiniScene &sc, int objIdx, int lane, int bounce) {
    int sp = 0;
    int st[16];
    st[sp++] = objIdx & 7;
    while (sp > 0) {
        int node = st[--sp];
        int tag = sc.blasData[16 + (node & 7)];
        if (tag < 0) continue;
        if (tag > 0) {
#pragma unroll 1
            for (int k = 0; k < tag; k++) {
                if (intersectMiniPrim(sc, objIdx, lane, bounce)) {
                    return true;
                }
            }
        } else if (sp + 2 <= 16) {
            st[sp++] = (node + 1) & 7;
            st[sp++] = (node + 2) & 7;
        }
    }
    return false;
}

__device__ __forceinline__ bool visibilityCheck(const MiniScene &sc, int lane, int bounce, float maxT) {
    if (maxT <= 1e-4f) return true;
#if !USE_EARLY_RET
    bool occluded = false;
#endif
    if (sc.tlasRoot >= 0) {
        int sp = 0;
        int st[32];
        st[sp++] = sc.tlasRoot;
        while (sp > 0) {
            const MiniNode node = sc.tlasNodes[st[--sp]];
            if (((node.hitMask >> lane) & 1U) == 0U) continue;
            if (node.primCount > 0) {
#pragma unroll 1
                for (int i = 0; i < node.primCount; i++) {
                    int objIdx = sc.tlasObjIdx[node.primOffset + i];
#if USE_EARLY_RET
                    if (innerBlas(sc, objIdx, lane, bounce)) return false;
#else
                    if (innerBlas(sc, objIdx, lane, bounce)) occluded = true;
#endif
                }
            } else if (sp + 2 <= 32) {
                st[sp++] = node.left;
                st[sp++] = node.right;
            }
        }
    }
#if USE_EARLY_RET
    return true;
#else
    return !occluded;
#endif
}

__device__ __forceinline__ float sampleMiniNEE(const MiniScene &sc, int lane, int bounce) {
    if (sc.table == nullptr || sc.tableSize <= 0) return 0.0f;
    float rad = 0.0f;
    if ((lane & 3) == 2) {
        rad = sc.table[(lane + bounce) % sc.tableSize];
    } else {
        float t = sc.table[(lane * 3 + bounce) % sc.tableSize];
        if (t > 0.01f) {
            rad = expf(-1.0f / (t + 0.1f));
        }
    }
    if (rad <= 0.0f) return 0.0f;
    float maxT = 1.0f + sc.table[(lane + 1) % sc.tableSize];
    if (!visibilityCheck(sc, lane, bounce, maxT)) return 0.0f;
    return rad * sc.table[(lane + 2) % sc.tableSize];
}

__global__ __launch_bounds__(128) void miniKernel(MiniScene sc, int width, int height,
                                                  int maxDepth, int batchSpp,
                                                  double *outX, double *outY,
                                                  double *outZ, unsigned long long *counts) {
    int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int s = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= width || y >= height || s >= batchSpp) return;

    int lane = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    float acc = 0.0f;

#pragma unroll 1
    for (int bounce = 0; bounce < maxDepth; bounce++) {
        // Light loop: reads 4 lights (96 bytes). Faults at i=4 if lightCount UR is clobbered > 4.
        const int nLights = sc.lightCount;
        const MiniLight *lights = sc.lights;
        if (nLights > 0 && lights != nullptr) {
#pragma unroll 1
            for (int i = 0; i < nLights; i++) {
                MiniLight ls = lights[i];
                float dx = ls.x - (float)(lane + bounce);
                float dy = ls.y - (float)y;
                float dz = ls.z - (float)x;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 1e-6f && d2 < ls.r * ls.r) {
                    acc += ls.r / (d2 + 1.0f);
                }
            }
        }

        // Exact warp z=1 bounce divergence from block (43,97,5):
        if (bounce == 1 && lane == 15) break;
        if (bounce == 2 && (lane == 0 || lane == 16 || lane == 22 || lane == 23)) break;
        if (bounce == 3 && (lane == 1 || lane == 2 || lane == 3 || lane == 7 ||
                            lane == 10 || lane == 17 || lane == 18 ||
                            lane == 24 || lane == 25 || lane == 26)) break;

        bool isDelta = true;
        if (bounce == 1 && (lane == 2 || lane == 22 || lane == 23 || lane == 25)) {
            isDelta = false;
        } else if (bounce == 2 && (lane == 1 || lane == 2 || lane == 3 || lane == 7 ||
                                   lane == 10 || lane == 17 || lane == 18 ||
                                   lane == 24 || lane == 25 || lane == 26)) {
            isDelta = false;
        }

        if (!isDelta) {
            acc += sampleMiniNEE(sc, lane, bounce);
        }

        if (bounce >= 4 && ((lane + bounce) & 1) == 0) break;
        if (bounce >= 7) break;
    }

    if (!isfinite(acc)) return;
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    if (sc.table != nullptr && sc.tableSize > 0) {
        int idxT = (lane & 3) % sc.tableSize;
        cx = sc.table[idxT];
        cy = sc.table[(idxT + 1) % sc.tableSize];
        cz = sc.table[(idxT + 2) % sc.tableSize];
    }
    int px = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int py = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    size_t pix = (size_t)py * (size_t)width + (size_t)px;
    atomicAdd(&outX[pix], (double)(acc * cx));
    atomicAdd(&outY[pix], (double)(acc * cy));
    atomicAdd(&outZ[pix], (double)(acc * cz));
    atomicAdd(&counts[pix], 1ULL);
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
    size_t sz = ((bytes + gran - 1) / gran) * gran;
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
    return (void *)(va + 0x100); // guaranteed lo32 = 0x100 > 4 (POS)!
}

static unsigned int bits(const int *lanes, int n) {
    unsigned int m = 0;
    for (int i = 0; i < n; i++) m |= (1U << lanes[i]);
    return m;
}

int main() {
    MiniLight h_lights[4] = {
        {0.f, 480.f, -192.f, 72.f, 0.f, 0.f},
        {360.f, 240.f, -462.f, 18.f, 0.f, 0.f},
        {720.f, 480.f, -192.f, 72.f, 0.f, 0.f},
        {0.f, 480.f, 0.f, 180.f, 0.f, 0.f},
    };
    // Exact 9-node TLAS from trace_vis on block (43,97,5) warp z=1 bounce 2:
    // 10 NEE lanes: 1=(1,0), 2=(2,0), 3=(3,0), 7=(7,0), 10=(2,1), 17=(1,2), 18=(2,2), 24=(0,3), 25=(1,3), 26=(2,3)
    const int n6_hit[] = {1, 2, 3, 7, 17, 18, 24};
    const int n8_hit[] = {2, 18, 24};
    const int n3_hit[] = {1, 3, 7, 10, 26}; // lane 25 misses n3 -> RET_TRUE
    MiniNode h_tlas[9] = {
        /*0*/ {1, 6, 0, 0, 0xFFFFFFFFU},
        /*1*/ {2, 5, 0, 0, 0xFFFFFFFFU},
        /*2*/ {3, 4, 0, 0, 0xFFFFFFFFU},
        /*3*/ {0, 0, 0, 2, bits(n3_hit, 5)}, // leaf(2): obj6, obj2
        /*4*/ {0, 0, 2, 1, 0xFFFFFFFFU},     // leaf(1): obj1
        /*5*/ {0, 0, 0, 0, 0U},              // miss
        /*6*/ {7, 8, 0, 0, bits(n6_hit, 7)},
        /*7*/ {0, 0, 3, 2, 0xFFFFFFFFU},     // leaf(2): obj7, obj3
        /*8*/ {0, 0, 5, 2, bits(n8_hit, 3)}, // leaf(2): obj5, obj4
    };
    int h_objIdx[7] = {6, 2, 1, 7, 3, 5, 4};

    // blasData[0..7]=kind, [8..15]=occludeLaneMask per obj, [16..23]=tag
    const int o5[] = {2, 18};
    const int o4[] = {24};
    const int o3[] = {17};
    const int o6[] = {3, 10, 26};
    const int o2[] = {7};
    int h_blas[24] = {
        0, 2, 0, 1, 0, 0, 2, 0,
        0, 0, (int)bits(o2, 1), (int)bits(o3, 1), (int)bits(o4, 1), (int)bits(o5, 2), (int)bits(o6, 3), 0,
        2, 1, 2, 1, 2, 1, 2, 1
    };
    float h_table[16];
    for (int i = 0; i < 16; i++) h_table[i] = 0.1f * (float)(i + 1);

    MiniLight *d_lights = nullptr;
    MiniNode *d_tlas = nullptr;
    int *d_objIdx = nullptr, *d_blas = nullptr;
    cudaMalloc(&d_lights, sizeof(h_lights));
    cudaMalloc(&d_tlas, sizeof(h_tlas));
    cudaMalloc(&d_objIdx, sizeof(h_objIdx));
    cudaMalloc(&d_blas, sizeof(h_blas));
    cudaMemcpy(d_lights, h_lights, sizeof(h_lights), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tlas, h_tlas, sizeof(h_tlas), cudaMemcpyHostToDevice);
    cudaMemcpy(d_objIdx, h_objIdx, sizeof(h_objIdx), cudaMemcpyHostToDevice);
    cudaMemcpy(d_blas, h_blas, sizeof(h_blas), cudaMemcpyHostToDevice);

    const int W = 64, H = 32, SPP = 8;
    size_t np = (size_t)W * (size_t)H;
    float *d_table = (float *)allocVmmPos(sizeof(h_table) + 0x100, 0x0000700000000000ULL);
    double *d_x = (double *)allocVmmPos(np * sizeof(double) + 0x100, 0x0000700001000000ULL);
    double *d_y = (double *)allocVmmPos(np * sizeof(double) + 0x100, 0x0000700002000000ULL);
    double *d_z = (double *)allocVmmPos(np * sizeof(double) + 0x100, 0x0000700003000000ULL);
    unsigned long long *d_c = (unsigned long long *)allocVmmPos(np * sizeof(unsigned long long) + 0x100, 0x0000700004000000ULL);
    cudaMemcpy(d_table, h_table, sizeof(h_table), cudaMemcpyHostToDevice);
    cudaMemset(d_x, 0, np * sizeof(double));
    cudaMemset(d_y, 0, np * sizeof(double));
    cudaMemset(d_z, 0, np * sizeof(double));
    cudaMemset(d_c, 0, np * sizeof(unsigned long long));

    MiniScene sc{d_lights, 4, d_tlas, 0, d_objIdx, d_blas, d_table, 16};
    dim3 block(8, 4, 4);
    dim3 grid(W / 8, H / 4, SPP / 4);
    miniKernel<<<grid, block>>>(sc, W, H, 32, SPP, d_x, d_y, d_z, d_c);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("OK USE_EARLY_RET=%d\n", USE_EARLY_RET);
    return 0;
}
