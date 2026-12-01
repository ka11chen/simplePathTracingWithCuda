#!/usr/bin/env python3
"""
Add host main() to stripped variants. Cut ALL host-only code (GpuRenderSession
and everything after), keep only device functions + renderSamplesKernel kernel.
"""

import os

REPO = "/home/eggrror404/Projects/hw/pp/simplePathTracingWithCuda"
OUT = "/home/eggrror404/Projects/hw/pp/simplePathTracingWithCuda/repro_ptxas_ur_bug"

host_main = r'''

// ===== Minimal host (stripped variant runner) =====
int main() {
    const int W = 720, H = 480;
    const int NP = W * H;
    const int SPP = 64;
    const int MAX_DEPTH = 32;

    GpuLightSource h_lights[4] = {
        {{0.0f, 5.0f, 0.0f}, 1.0f, 0, 0},
        {{0.0f, -5.0f, 0.0f}, 1.0f, 1, 0},
        {{5.0f, 0.0f, 0.0f}, 0.5f, 2, 0},
        {{-5.0f, 0.0f, 0.0f}, 0.3f, 3, 0},
    };
    GpuColorXYZ h_xyz[100] = {};
    for (int i = 0; i < 100; i++) { h_xyz[i].X = (GpuReal)i * 0.01f; h_xyz[i].Y = 0; h_xyz[i].Z = 0; }

    GpuLightSource *d_lights;
    GpuColorXYZ *d_xyz;
    double *d_accumX, *d_accumY, *d_accumZ;
    unsigned long long *d_counts;
    GpuPrim *d_prims;
    GpuBvhNode *d_blas, *d_tlas;
    int *d_tlasObj;
    GpuObject *d_objects;
    GpuInterface *d_interfaces;
    GpuTexture *d_textures;

    cudaMalloc(&d_lights, 4 * sizeof(GpuLightSource));
    cudaMalloc(&d_xyz, 100 * sizeof(GpuColorXYZ));
    cudaMalloc(&d_accumX, NP * sizeof(double));
    cudaMalloc(&d_accumY, NP * sizeof(double));
    cudaMalloc(&d_accumZ, NP * sizeof(double));
    cudaMalloc(&d_counts, NP * sizeof(unsigned long long));
    cudaMalloc(&d_prims, sizeof(GpuPrim));
    cudaMalloc(&d_blas, sizeof(GpuBvhNode));
    cudaMalloc(&d_tlas, sizeof(GpuBvhNode));
    cudaMalloc(&d_tlasObj, sizeof(int));
    cudaMalloc(&d_objects, sizeof(GpuObject));
    cudaMalloc(&d_interfaces, sizeof(GpuInterface));
    cudaMalloc(&d_textures, sizeof(GpuTexture));
    cudaMemcpy(d_lights, h_lights, 4 * sizeof(GpuLightSource), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xyz, h_xyz, 100 * sizeof(GpuColorXYZ), cudaMemcpyHostToDevice);
    cudaMemset(d_accumX, 0, NP * sizeof(double));
    cudaMemset(d_accumY, 0, NP * sizeof(double));
    cudaMemset(d_accumZ, 0, NP * sizeof(double));
    cudaMemset(d_counts, 0, NP * sizeof(unsigned long long));

    GpuPrim h_prim{};
    h_prim.type = 1; // GPU_PRIM_SPHERE
    h_prim.objIdx = 0;
    h_prim.a = {0.0f, 0.0f, 0.0f};
    h_prim.b = {0.5f, 0.0f, 0.0f};
    h_prim.c = {0,0,0};
    h_prim.normal = {0,0,0};
    h_prim.vertOffset = 0;
    h_prim.vertCount = 0;
    cudaMemcpy(d_prims, &h_prim, sizeof(GpuPrim), cudaMemcpyHostToDevice);

    GpuBvhNode h_blas{};
    h_blas.bmin = {-0.5f, -0.5f, -0.5f};
    h_blas.bmax = {0.5f, 0.5f, 0.5f};
    h_blas.left = -1; h_blas.right = -1;
    h_blas.primOffset = 0; h_blas.primCount = 1;
    cudaMemcpy(d_blas, &h_blas, sizeof(GpuBvhNode), cudaMemcpyHostToDevice);

    GpuBvhNode h_tlas{};
    h_tlas.bmin = {-0.5f, -0.5f, -0.5f};
    h_tlas.bmax = {0.5f, 0.5f, 0.5f};
    h_tlas.left = -1; h_tlas.right = -1;
    h_tlas.primOffset = 0; h_tlas.primCount = 1;
    cudaMemcpy(d_tlas, &h_tlas, sizeof(GpuBvhNode), cudaMemcpyHostToDevice);

    int h_tlasObj[1] = {0};
    cudaMemcpy(d_tlasObj, h_tlasObj, sizeof(int), cudaMemcpyHostToDevice);

    GpuObject h_obj{};
    h_obj.blasRoot = 0;
    h_obj.ifaceIdx = 0;
    cudaMemcpy(d_objects, &h_obj, sizeof(GpuObject), cudaMemcpyHostToDevice);

    GpuInterface h_iface{};
    h_iface.inTexIdx = 0;
    h_iface.outTexIdx = 0;
    h_iface.roughness = 0.0f;
    cudaMemcpy(d_interfaces, &h_iface, sizeof(GpuInterface), cudaMemcpyHostToDevice);

    GpuTexture h_tex{};
    h_tex.tags = 0;
    h_tex.refrKind = 1;
    h_tex.baseKind = 0;
    h_tex.sigmaKind = 0;
    h_tex.phaseKind = 0;
    h_tex.concentration = 0.0f;
    h_tex.refrLutOffset = -1;
    h_tex.baseLutOffset = -1;
    h_tex.sigmaLutOffset = -1;
    cudaMemcpy(d_textures, &h_tex, sizeof(GpuTexture), cudaMemcpyHostToDevice);

    GpuSceneView scene{};
    scene.lights = d_lights;
    scene.lightCount = 4;
    scene.xyzTable = d_xyz;
    scene.xyzCount = 100;
    scene.cam = {2.0f, 2.0f, -1.0f, 1.0f, -1.0f, 1.0f, 5.0f, {0,0,0}};
    scene.tlasRoot = 0;
    scene.objects = d_objects;
    scene.interfaces = d_interfaces;
    scene.textures = d_textures;
    scene.prims = d_prims;
    scene.blasNodes = d_blas;
    scene.tlasNodes = d_tlas;
    scene.tlasObjIndices = d_tlasObj;
    scene.polyVerts3D = nullptr;
    scene.polyVerts2D = nullptr;
    scene.customLuts = nullptr;
    scene.agEta = nullptr; scene.auEta = nullptr; scene.cuEta = nullptr;
    scene.feEta = nullptr; scene.glassEta = nullptr; scene.sapphireEC = nullptr;
    scene.agCount = 0; scene.auCount = 0; scene.cuCount = 0;
    scene.feCount = 0; scene.glassCount = 0; scene.sapphireCount = 0;

    dim3 block(8, 4, 4);
    dim3 grid((W + 7) / 8, (H + 3) / 4, (SPP + 3) / 4);

    renderSamplesKernel<<<grid, block>>>(scene, W, H, MAX_DEPTH, 42u, 0, SPP,
                                         d_accumX, d_accumY, d_accumZ, d_counts);
    cudaDeviceSynchronize();

    printf("DONE\n");
    cudaFree(d_lights);
    cudaFree(d_xyz);
    cudaFree(d_accumX);
    cudaFree(d_accumY);
    cudaFree(d_accumZ);
    cudaFree(d_counts);
    cudaFree(d_prims);
    cudaFree(d_blas);
    cudaFree(d_tlas);
    cudaFree(d_tlasObj);
    cudaFree(d_objects);
    cudaFree(d_interfaces);
    cudaFree(d_textures);
    return 0;
}
'''

for v in range(8):
    src_path = f"{OUT}/stripped_v{v}.cu"
    if not os.path.exists(src_path):
        continue
    
    with open(src_path, "r") as f:
        src = f.read()
    
    # Cut everything from "struct GpuRenderSession" onwards (host-only code)
    session_idx = src.find("struct GpuRenderSession")
    if session_idx >= 0:
        src = src[:session_idx]
    
    # Also remove any remaining host-only functions before GpuRenderSession
    # Remove gpuInitDevice, gpuCreateSession, gpuFreeScene, launchSamples, etc.
    # These are between resolvePixelsKernel and GpuRenderSession
    # Find "void gpuInitDevice" and cut from there
    gpu_init_idx = src.find("void gpuInitDevice")
    if gpu_init_idx >= 0:
        src = src[:gpu_init_idx]
    
    # Remove resolvePixelsKernel if it references host-only stuff
    # Actually keep it - it's a __global__ kernel
    
    # Append host main
    src += host_main
    
    with open(src_path, "w") as f:
        f.write(src)
    print(f"Updated stripped_v{v}.cu")
