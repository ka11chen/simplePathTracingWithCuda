#!/usr/bin/env python3
"""
Generate a self-contained reproducer from efba1c8:src/gpu_render.cu.
1. Extract device code (lines 1-1291, before host code)
2. Replace #include lines with #include "gpu_scene.cuh" (provides all types)
3. Append minimal host main()
4. Write to stdout
Compile with: nvcc -O3 -lineinfo -std=c++17 -arch=sm_90 -I./src -I./include minimal.cu -o minimal
"""
import subprocess, sys

repo = "/home/eggrror404/Projects/hw/pp/simplePathTracingWithCuda"

# Extract device code from efba1c8 gpu_render.cu (lines 1-1291)
device_code = subprocess.check_output(
    ["git", "-C", repo, "show", "efba1c8:src/gpu_render.cu"], text=True
).splitlines()[:1291]

# Replace #include lines with #include "gpu_scene.cuh"
filtered = []
for line in device_code:
    stripped = line.strip()
    if stripped.startswith("#include"):
        if "gpu_scene.cuh" in stripped or "gpu_render.h" in stripped:
            filtered.append('#include "gpu_scene.cuh"')
        else:
            filtered.append(line)
    else:
        filtered.append(line)
device_code = "\n".join(filtered)

# Minimal host main
host_main = r'''

// ===== Minimal host =====
int main() {
    const int W = 720, H = 480;
    const int NP = W * H;
    const int SPP = 64;
    const int MAX_DEPTH = 32;

    // 4 lights (same as bench scene)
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
    // Minimal scene: 1 sphere prim, 1 BLAS leaf, 1 TLAS leaf -> object 0
    cudaMalloc(&d_prims, sizeof(GpuPrim));
    cudaMalloc(&d_blas, sizeof(GpuBvhNode));
    cudaMalloc(&d_tlas, sizeof(GpuBvhNode));
    cudaMalloc(&d_tlasObj, sizeof(int));
    cudaMalloc(&d_objects, sizeof(GpuObject));
    // Minimal interface + texture for sampleBSDF
    cudaMalloc(&d_interfaces, sizeof(GpuInterface));
    cudaMalloc(&d_textures, sizeof(GpuTexture));
    cudaMemcpy(d_lights, h_lights, 4 * sizeof(GpuLightSource), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xyz, h_xyz, 100 * sizeof(GpuColorXYZ), cudaMemcpyHostToDevice);
    cudaMemset(d_accumX, 0, NP * sizeof(double));
    cudaMemset(d_accumY, 0, NP * sizeof(double));
    cudaMemset(d_accumZ, 0, NP * sizeof(double));
    cudaMemset(d_counts, 0, NP * sizeof(unsigned long long));

    // Sphere prim: center (0,0,0), radius 0.5 — small enough that only some rays hit
    GpuPrim h_prim{};
    h_prim.type = 1; // GPU_PRIM_SPHERE
    h_prim.objIdx = 0;
    h_prim.a = {0.0f, 0.0f, 0.0f};  // center
    h_prim.b = {0.5f, 0.0f, 0.0f};  // b.x = radius
    h_prim.c = {0,0,0};
    h_prim.normal = {0,0,0};
    h_prim.vertOffset = 0;
    h_prim.vertCount = 0;
    cudaMemcpy(d_prims, &h_prim, sizeof(GpuPrim), cudaMemcpyHostToDevice);

    // BLAS leaf: 1 prim, bounding box covering the sphere
    GpuBvhNode h_blas{};
    h_blas.bmin = {-0.5f, -0.5f, -0.5f};
    h_blas.bmax = {0.5f, 0.5f, 0.5f};
    h_blas.left = -1; h_blas.right = -1;
    h_blas.primOffset = 0; h_blas.primCount = 1;
    cudaMemcpy(d_blas, &h_blas, sizeof(GpuBvhNode), cudaMemcpyHostToDevice);

    // TLAS leaf: 1 object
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

    // Minimal interface + texture
    GpuInterface h_iface{};
    h_iface.inTexIdx = 0;
    h_iface.outTexIdx = 0;
    h_iface.roughness = 0.0f;  // delta -> specular
    cudaMemcpy(d_interfaces, &h_iface, sizeof(GpuInterface), cudaMemcpyHostToDevice);

    GpuTexture h_tex{};
    h_tex.tags = 0;
    h_tex.refrKind = 1;  // PT_REFR_PLASTIC
    h_tex.baseKind = 0;  // PT_BASE_WHITE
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

print(device_code)
print(host_main)
