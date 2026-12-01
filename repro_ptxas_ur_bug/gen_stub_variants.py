#!/usr/bin/env python3
"""
Progressive stripping: replace function bodies with stubs to find minimal
reproduction of the sm_90 ptxas UR clobber bug.

Strategy:
  Start with efba1c8 gpu_render.cu (confirmed reproduces on nano5).
  Replace function bodies with stubs (return 0 / false / default).
  Test each variant under memcheck on nano5.
  When bug disappears, the last stubbed function is part of the trigger.

Stubs replace the function BODY but keep the signature, so callers still compile.

Usage:
  python3 gen_stub_variants.py --list
  python3 gen_stub_variants.py --variant N
  python3 gen_stub_variants.py --all
"""

import subprocess, sys, os, re

REPO = "/home/eggrror404/Projects/hw/pp/simplePathTracingWithCuda"
OUT = "/home/eggrror404/Projects/hw/pp/simplePathTracingWithCuda/repro_ptxas_ur_bug"

# Read efba1c8 source
device_code = subprocess.check_output(
    ["git", "-C", REPO, "show", "efba1c8:src/gpu_render.cu"], text=True
)
lines = device_code.splitlines()

def find_func_boundaries(lines):
    """Find (name, start_line, end_line) for each __device__/__global__ function."""
    funcs = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "__device__" in line or "__global__" in line or "__host__" in line:
            m = re.search(r'(\w+)\s*\(', line)
            if m:
                name = m.group(1)
                start = i
                brace_depth = 0
                found_open = False
                j = i
                while j < len(lines):
                    brace_depth += lines[j].count("{") - lines[j].count("}")
                    if "{" in lines[j]:
                        found_open = True
                    if found_open and brace_depth == 0:
                        end = j
                        break
                    j += 1
                else:
                    end = j - 1
                funcs.append((name, start, end))
                i = end + 1
                continue
        i += 1
    return funcs

func_map = {name: (start, end) for name, start, end in find_func_boundaries(lines)}

# Stub return values by function name
STUB_RETURNS = {
    "sampleSSS": "return nextSimFail();",
    "evalCustomRealLut": "return (GpuReal)0.0;",
    "evalCustomComplexLut": "return GpuComplex{0, 0};",
    "evalTableRefr": "return GpuComplex{0, 0};",
    "samplePhaseDirection": "return GpuVec3{0, 0, 1};",
    "devBlackbody": "return 0.0;",
    "evalBaseColor": "return (GpuReal)0.8;",
    "evalSigmaS": "return (GpuReal)0.2;",
    "sampleGGX": "return GpuVec3{0, 0, 1};",
    "sampleCosine": "return GpuVec3{0, 0, 1};",
    "getRefractionDirection": "return GpuVec3{0, 0, 1};",
    "getFresnelTerm": "return (GpuReal)0.5;",
    "sampleBRDF": "return nextSimFail();",
    "sampleSpecular": "return nextSimFail();",
    "sampleBTDF": "return nextSimFail();",
    "sampleRefraction": "return nextSimFail();",
    "sampleDiffusion": "return nextSimFail();",
    "evalBSDF": "return (GpuReal)0.0;",
    "evalPBSDF": "return (GpuReal)0.0;",
    "evalPNEE": "return (GpuReal)0.0;",
    "rayXsegmentIntersection": "return false;",
}

# Variants: each stubs additional functions
VARIANTS = {
    0: [],                                     # baseline (efba1c8, reproduces)
    1: ["sampleSSS"],                          # stub sampleSSS
    2: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut"],  # + custom LUTs
    3: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr"],  # + table refr
    4: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection"],  # + phase
    5: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection", "devBlackbody"],  # + blackbody
    6: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection", "devBlackbody", "evalBaseColor", "evalSigmaS"],  # + color/sigma
    7: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection", "devBlackbody", "evalBaseColor", "evalSigmaS", "sampleGGX", "sampleCosine"],  # + GGX/cosine
}

def stub_function(source_lines, func_name):
    """Replace function body with a stub return."""
    if func_name not in func_map:
        print(f"WARNING: {func_name} not found in function map")
        return source_lines
    
    start, end = func_map[func_name]
    ret = STUB_RETURNS.get(func_name, "return 0;")
    
    # Find the function signature line (contains the name and opening paren)
    # Replace everything from start to end with stub
    sig_line = source_lines[start]
    # Find the closing ) of the signature (might span multiple lines)
    # For simplicity, replace from start line to end line with just the stub
    new_lines = source_lines[:start]
    new_lines.append(f"{sig_line.rstrip()} {{ {ret} }}")
    new_lines.extend(source_lines[end + 1:])
    return new_lines

def generate_variant(variant_num):
    """Generate variant source with stubs."""
    if variant_num not in VARIANTS:
        print(f"Unknown variant {variant_num}")
        return None
    
    stub_list = VARIANTS[variant_num]
    stripped = list(lines)
    
    for func_name in stub_list:
        stripped = stub_function(stripped, func_name)
    
    # Replace #include lines
    filtered = []
    for line in stripped:
        stripped_line = line.strip()
        if stripped_line.startswith("#include"):
            if "gpu_scene.cuh" in stripped_line or "gpu_render.h" in stripped_line:
                filtered.append('#include "gpu_scene.cuh"')
            else:
                filtered.append(line)
        else:
            filtered.append(line)
    
    # Add host main() - cut host session code
    src = "\n".join(filtered)
    
    # Cut from "struct GpuRenderSession" onwards
    session_idx = src.find("struct GpuRenderSession")
    if session_idx >= 0:
        src = src[:session_idx]
    
    # Cut from "void gpuInitDevice" onwards
    gpu_init_idx = src.find("void gpuInitDevice")
    if gpu_init_idx >= 0:
        src = src[:gpu_init_idx]
    
    # Add host main
    src += host_main()
    
    return src

def host_main():
    return r'''
// ===== Minimal host =====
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
    h_prim.type = 1; h_prim.objIdx = 0;
    h_prim.a = {0.0f, 0.0f, 0.0f}; h_prim.b = {3.0f, 0.0f, 0.0f};
    h_prim.c = {0,0,0}; h_prim.normal = {0,0,0};
    h_prim.vertOffset = 0; h_prim.vertCount = 0;
    cudaMemcpy(d_prims, &h_prim, sizeof(GpuPrim), cudaMemcpyHostToDevice);

    GpuBvhNode h_blas{};
    h_blas.bmin = {-3.0f, -3.0f, -3.0f}; h_blas.bmax = {3.0f, 3.0f, 3.0f};
    h_blas.left = -1; h_blas.right = -1;
    h_blas.primOffset = 0; h_blas.primCount = 1;
    cudaMemcpy(d_blas, &h_blas, sizeof(GpuBvhNode), cudaMemcpyHostToDevice);

    GpuBvhNode h_tlas{};
    h_tlas.bmin = {-3.0f, -3.0f, -3.0f}; h_tlas.bmax = {3.0f, 3.0f, 3.0f};
    h_tlas.left = -1; h_tlas.right = -1;
    h_tlas.primOffset = 0; h_tlas.primCount = 1;
    cudaMemcpy(d_tlas, &h_tlas, sizeof(GpuBvhNode), cudaMemcpyHostToDevice);

    int h_tlasObj[1] = {0};
    cudaMemcpy(d_tlasObj, h_tlasObj, sizeof(int), cudaMemcpyHostToDevice);

    GpuObject h_obj{}; h_obj.blasRoot = 0; h_obj.ifaceIdx = 0;
    cudaMemcpy(d_objects, &h_obj, sizeof(GpuObject), cudaMemcpyHostToDevice);

    GpuInterface h_iface{}; h_iface.inTexIdx = 0; h_iface.outTexIdx = 0; h_iface.roughness = 0.0f;
    cudaMemcpy(d_interfaces, &h_iface, sizeof(GpuInterface), cudaMemcpyHostToDevice);

    GpuTexture h_tex{};
    h_tex.tags = 0; h_tex.refrKind = 1; h_tex.baseKind = 0;
    h_tex.sigmaKind = 0; h_tex.phaseKind = 0; h_tex.concentration = 0.0f;
    h_tex.refrLutOffset = -1; h_tex.baseLutOffset = -1; h_tex.sigmaLutOffset = -1;
    cudaMemcpy(d_textures, &h_tex, sizeof(GpuTexture), cudaMemcpyHostToDevice);

    GpuSceneView scene{};
    scene.lights = d_lights; scene.lightCount = 4; scene.xyzTable = d_xyz;
    scene.xyzCount = 100; scene.cam = {2.0f, 2.0f, -1.0f, 1.0f, -1.0f, 1.0f, 5.0f, {0,0,0}};
    scene.tlasRoot = 0; scene.objects = d_objects; scene.interfaces = d_interfaces;
    scene.textures = d_textures; scene.prims = d_prims; scene.blasNodes = d_blas;
    scene.tlasNodes = d_tlas; scene.tlasObjIndices = d_tlasObj;
    scene.polyVerts3D = nullptr; scene.polyVerts2D = nullptr; scene.customLuts = nullptr;
    scene.agEta = nullptr; scene.auEta = nullptr; scene.cuEta = nullptr;
    scene.feEta = nullptr; scene.glassEta = nullptr; scene.sapphireEC = nullptr;
    scene.agCount = 0; scene.auCount = 0; scene.cuCount = 0;
    scene.feCount = 0; scene.glassCount = 0; scene.sapphireCount = 0;

    dim3 block(8, 4, 4);
    dim3 grid((W + 7) / 8, (H + 3) / 4, (SPP + 3) / 4);

    renderSamplesKernel<<<grid, block>>>(scene, W, H, MAX_DEPTH, 42u, 0, SPP,
                                         d_accumX, d_accumY, d_accumZ, d_counts);
    cudaDeviceSynchronize();

    printf("DONE\\n");
    cudaFree(d_lights); cudaFree(d_xyz); cudaFree(d_accumX); cudaFree(d_accumY);
    cudaFree(d_accumZ); cudaFree(d_counts); cudaFree(d_prims); cudaFree(d_blas);
    cudaFree(d_tlas); cudaFree(d_tlasObj); cudaFree(d_objects);
    cudaFree(d_interfaces); cudaFree(d_textures);
    return 0;
}
'''

def generate_all():
    """Generate all variant files."""
    os.makedirs(OUT, exist_ok=True)
    for v in sorted(VARIANTS.keys()):
        src = generate_variant(v)
        if src is None:
            continue
        fname = f"{OUT}/stub_v{v}.cu"
        with open(fname, "w") as f:
            f.write(src)
        print(f"Wrote {fname} (stubs: {VARIANTS[v]})")

def list_variants():
    print("Available variants:")
    for v in sorted(VARIANTS.keys()):
        print(f"  v{v}: stubs {VARIANTS[v]}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        list_variants()
    elif len(sys.argv) > 1 and sys.argv[1] == "--all":
        generate_all()
    elif len(sys.argv) > 1 and sys.argv[1].startswith("--variant"):
        v = int(sys.argv[1].split("=")[1]) if "=" in sys.argv[1] else int(sys.argv[2])
        src = generate_variant(v)
        if src:
            fname = f"{OUT}/stub_v{v}.cu"
            with open(fname, "w") as f:
                f.write(src)
            print(f"Wrote {fname} (stubs: {VARIANTS[v]})")
    else:
        print("Usage: python3 gen_stub_variants.py --list | --all | --variant=N")
