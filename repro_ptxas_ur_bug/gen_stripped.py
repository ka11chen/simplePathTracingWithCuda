#!/usr/bin/env python3
"""
Progressive stripping of efba1c8:src/gpu_render.cu to find minimal reproduction
of the sm_90 ptxas UR clobber bug.

Strategy:
  Start with full efba1c8 gpu_render.cu (confirmed reproduces on nano5).
  Remove functions/features one at a time, test each under memcheck.
  When bug disappears, the last removed function is part of the trigger.

Variants:
  v0  = efba1c8 baseline (known to reproduce)
  v1  = remove sampleSSS
  v2  = remove sampleSSS + evalCustomRealLut/evalCustomComplexLut
  v3  = v2 + evalTableRefr
  v4  = v3 + simplify evalRefractiveIndex (only AIR/PLASTIC cases)
  v5  = v4 + simplify evalBaseColor (only WHITE/BLACK)
  v6  = v5 + simplify evalSigmaS (only MARBLE)
  v7  = v6 + remove samplePhaseDirection
  v8  = v7 + simplify devBlackbody (constant)
  v9  = v8 + simplify evalLightIntensity (constant)
  v10 = v9 + remove rayXsegmentIntersection (unused for simple polygons)
  v11 = v10 + remove intersectPrim polygon cases (keep sphere only)
  v12 = v11 + remove anyHitObjectBlas (not called in simple path)

Usage:
  python3 gen_stripped.py --list      # list available strips
  python3 gen_stripped.py --variant N  # generate variant N
  python3 gen_stripped.py --all        # generate all variants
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
    """Find (name, start_line, end_line) for each function."""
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

# Define which functions to remove at each variant level
# Format: variant_num -> list of function names to remove (cumulative)
REMOVES = {
    0: [],                                     # baseline
    1: ["sampleSSS"],                          # remove subsurface scattering
    2: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut"],  # + remove custom LUTs
    3: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr"],  # + remove table refr
    4: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection"],  # + remove phase direction
    5: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection", "devBlackbody"],  # + simplify blackbody
    6: ["sampleSSS", "evalCustomRealLut", "evalCustomComplexLut", "evalTableRefr", "samplePhaseDirection", "devBlackbody", "evalBaseColor", "evalSigmaS"],  # + simplify color/sigma
}

def remove_functions(source_lines, func_names_to_remove):
    """Remove specified functions from source lines."""
    result = []
    skip_ranges = []
    for name in func_names_to_remove:
        if name in func_map:
            start, end = func_map[name]
            skip_ranges.append((start, end))
    
    skip_ranges.sort()
    
    i = 0
    skip_idx = 0
    while i < len(source_lines):
        if skip_idx < len(skip_ranges) and i == skip_ranges[skip_idx][0]:
            # Skip this range
            i = skip_ranges[skip_idx][1] + 1
            skip_idx += 1
            # Also skip the blank line after
            while i < len(source_lines) and source_lines[i].strip() == "":
                i += 1
            continue
        result.append(source_lines[i])
        i += 1
    
    return result

def generate_variant(variant_num):
    """Generate variant source code."""
    if variant_num not in REMOVES:
        print(f"Unknown variant {variant_num}")
        return None
    
    remove_list = REMOVES[variant_num]
    stripped = remove_functions(lines, remove_list)
    
    # Replace #include lines with inline includes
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
    
    return "\n".join(filtered)

def generate_all():
    """Generate all variant files."""
    os.makedirs(OUT, exist_ok=True)
    
    for v in sorted(REMOVES.keys()):
        src = generate_variant(v)
        if src is None:
            continue
        fname = f"{OUT}/stripped_v{v}.cu"
        with open(fname, "w") as f:
            f.write(src)
        print(f"Wrote {fname} (removes: {REMOVES[v]})")

def list_variants():
    """List all variants."""
    print("Available variants:")
    for v in sorted(REMOVES.keys()):
        print(f"  v{v}: removes {REMOVES[v]}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--list":
        list_variants()
    elif len(sys.argv) > 1 and sys.argv[1] == "--all":
        generate_all()
    elif len(sys.argv) > 1 and sys.argv[1].startswith("--variant"):
        v = int(sys.argv[1].split("=")[1]) if "=" in sys.argv[1] else int(sys.argv[2])
        src = generate_variant(v)
        if src:
            fname = f"{OUT}/stripped_v{v}.cu"
            with open(fname, "w") as f:
                f.write(src)
            print(f"Wrote {fname} (removes: {REMOVES[v]})")
    else:
        print("Usage: python3 gen_stripped.py --list | --all | --variant=N")
