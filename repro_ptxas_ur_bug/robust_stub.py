import sys

file = sys.argv[1]
func_name = sys.argv[2]
ret_stub = sys.argv[3]

with open(file) as f:
    lines = f.readlines()

# Find the function definition
i = 0
found = False
while i < len(lines):
    line = lines[i]
    if func_name + "(" in line:
        # Check if this is a function definition
        is_def = False
        for k in range(max(0, i-5), i+1):
            if "__device__" in lines[k] or "__global__" in lines[k] or "__host__" in lines[k]:
                is_def = True
                break
        if is_def:
            # Find the opening brace
            brace_line = None
            for j in range(i, len(lines)):
                if "{" in lines[j]:
                    brace_line = j
                    break
            if brace_line is None:
                print(f"WARNING: No opening brace found for {func_name}")
                sys.exit(1)
            
            # Find the matching closing brace
            brace_depth = 0
            end_line = None
            for j in range(brace_line, len(lines)):
                brace_depth += lines[j].count("{") - lines[j].count("}")
                if brace_depth == 0 and j > brace_line:
                    end_line = j
                    break
            if end_line is None:
                print(f"WARNING: No closing brace found for {func_name}")
                sys.exit(1)
            
            # Build the signature from decl_start to brace_line (excluding the {)
            decl_start = i
            # Walk back to find the start of the declaration
            k = decl_start
            while k > 0:
                prev = lines[k-1].strip()
                if prev and not prev.startswith("//") and not prev.startswith("/*"):
                    # Check if previous line is a continuation
                    if not prev.endswith(("{", "}", ";", ",", "&", "*", "=", ":")):
                        # Not a continuation, stop
                        break
                    decl_start = k - 1
                    k -= 1
                else:
                    break
            
            sig_parts = []
            for j in range(decl_start, brace_line + 1):
                part = lines[j].rstrip()
                part = part.replace("{", "").rstrip()
                if part:
                    sig_parts.append(part)
            sig = " ".join(sig_parts)
            
            new_lines = lines[:decl_start] + [sig + " { " + ret_stub + " }\n"] + lines[end_line+1:]
            with open(file, 'w') as f:
                f.writelines(new_lines)
            print(f"Stubbed {func_name} (lines {decl_start+1}-{end_line+1})")
            found = True
            break
    i += 1

if not found:
    print(f"WARNING: {func_name} not found")
    sys.exit(1)
