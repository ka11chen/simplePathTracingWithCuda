#!/usr/bin/env python3
"""Verify the ptxas sm_90 UR-clobber signature in emitted SASS.

The bug: ptxas loads a uniform scalar (e.g. the loop-count itemCount) from the
constant bank into a warp-uniform register URx before a divergent loop, uses
URx as the inner-loop bound (ISETP ... URx), and later reuses the SAME URx for
a 64-bit `ULDC.64 URx, c[0x0][...]` (e.g. in the kernel epilogue) without any
intervening redefinition and without reconverging the warp.
"""
import re, sys

def render_fn(txt, kern):
    m = re.search(r"Function : \S*%s.*?(?=Function :|\Z)" % kern, txt, re.S)
    return m.group(0) if m else ""

def instrs(fn):
    out = []
    for line in fn.splitlines():
        m = re.search(r"/\*([0-9a-f]+)\*/\s+(.*)", line)
        if m:
            out.append((int(m.group(1), 16), m.group(2).split("/*")[0].strip()))
    return sorted(out)

def writes_to(txt, ur):
    m = re.match(r"\w+(?:\.\w+)*\s+UR%d\b" % ur, txt)
    return bool(m)

def signature(fn):
    ins = instrs(fn)
    for a, t in ins:
        m = re.match(r"ULDC\s+UR(\d+),\s*c\[0x0\]\[(0x[0-9a-f]+)\]", t)
        if not m:
            continue
        ur = int(m.group(1)); off = m.group(2)
        # URx not redefined before the inner-loop bound check ...
        used = False
        for a2, t2 in ins:
            if a2 <= a: continue
            if writes_to(t2, ur): break          # URx redefined first -> not this load
            if t2.startswith("ISETP") and re.search(r"\bUR%d\b" % ur, t2):
                used = True; break
        if not used:
            continue
        # ... then reused by a later 64-bit ULDC.64 URx, again without redefinition
        for a3, t3 in ins:
            if a3 <= a2: continue
            if writes_to(t3, ur) and not re.match(r"ULDC.64\s+UR%d\b" % ur, t3): break
            if re.match(r"ULDC.64\s+UR%d\b" % ur, t3):
                return True, ur, off
    return False, None, None

if __name__ == "__main__":
    kern = sys.argv[2] if len(sys.argv) > 2 else "reproKernel"
    ok, ur, off = signature(render_fn(open(sys.argv[1]).read(), kern))
    print("ptxas sm_90 UR-clobber signature:", "PRESENT" if ok else "absent",
          ("UR%d" % ur) if ur is not None else "", off or "")
    sys.exit(0 if ok else 1)
