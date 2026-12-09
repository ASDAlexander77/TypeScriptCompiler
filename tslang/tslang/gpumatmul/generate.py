"""gpuMatMul's kernels (docs/gpu.md), made from MLIR's linalg.matmul and checked in as gpumatmul.ll, which tslang
carries (embed.cmake) and gpu.cpp links into a kernel that calls gpuMatMul. Run by hand, with the MLIR tools of the
LLVM tslang builds with (no NVPTX backend needed: this writes LLVM IR):

    python generate.py <llvm bin dir>        e.g. python generate.py I:/TypeScriptCompiler/3rdParty/llvm/x64/release/bin

Per element type (f32, f64), form (nn: A·B, nt: A·Bᵀ, tn: Aᵀ·B) and accumulate (C += A·B) or not (C = A·B):

  1. a linalg function on a block's whole tile of C, `full` (64 x 64), tiled, vectorized and mapped to 8 x 8
     threads by schedule.mlir.in, bufferized, its vectors lowered, outlined as a GPU kernel and converted to NVVM,
     then to LLVM IR;
  2. the kernel made a device function of the variant's own (internal), its thread ids tslang's stubs
     (`__tslang_gpu_thread_index` and its `|1`), which gpu.cpp lowers for NVIDIA, AMD and Intel alike; with `edge`,
     for a tile at C's right or bottom edge (up to 64 x 64), written here in LLVM IR (edge());
  3. the entry point `tslang_gpumm_<T>_<form>[_acc](ptr C, ptr A, ptr B, i32 m, i32 n, i32 k)`: called by every
     thread of a block of 8 x 8 on a grid of ceil(n / 64) x min(ceil(m / 64), 65535) x ceil(ceil(m / 64) / 65535)
     blocks (x over C's columns, y over its rows, z over slabs of 65535 rows of tiles: a CUDA grid's y and z are
     65535 blocks at most), it takes its block's tile (`__tslang_gpu_block_index`: row z * 65535 + y, column x) and
     calls `full` or `edge` on it. (No division there: one cost a·b a quarter of its speed on NVIDIA and over half
     on AMD.) `full` is called in two places: where every row of the three tiles starts 16 bytes aligned (the data
     aligned so, the row strides multiples of 16 bytes), told so, which makes its rows loads of 16 bytes (on the RTX
     5080 a·b 17 -> 24 TFLOPS at 4096³), and otherwise.

The variants are linked into one module, with no target: gpumatmul.ll. Rerunning on the same LLVM writes the same file.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = ["f32", "f64"]
FORMS = ["nn", "nt", "tn"]
# Waves per SIMD for AMD's GPUs (the fewest, the most), which gpu.cpp puts on the kernel: LLVM otherwise keeps the
# registers few enough for 7 waves, and pairs fewer multiply-adds into v_dual_fmac. Measured on an RX 7900 XTX
# (gfx1100), floats in TFLOPS at 1024^3 / 4096^3: a·b 8-9 / 12.5 as LLVM picks, 14 / 19.5 at up to 4 waves; a·bT
# and aT·b gain at up to 6 (7.5 / 8.8 and 16.7 / 19.2 from 5.7 / 7.4 and 12 / 17) and lose half at 4. numbers do not
# change.
AMD_WAVES = {("f32", "nn"): "1,4", ("f32", "nt"): "1,6", ("f32", "tn"): "1,6"}

# the operands' indexing maps per form (d0: C's row, d1: C's column, d2: k)
MAPS = {
    "nn": None,
    "nt": ("affine_map<(d0, d1, d2) -> (d0, d2)>", "affine_map<(d0, d1, d2) -> (d1, d2)>"),
    "tn": ("affine_map<(d0, d1, d2) -> (d2, d0)>", "affine_map<(d0, d1, d2) -> (d2, d1)>"),
}


def run(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit("failed: " + " ".join(args) + "\n" + result.stderr)
    return result.stdout


def payload(t, form, acc):
    """`full`, on a tile: memrefs of a row stride of their own (the matrices' rows), elements contiguous"""
    full_a = {"nn": "64x?", "nt": "64x?", "tn": "?x64"}[form]
    full_b = {"nn": "?x64", "nt": "64x?", "tn": "?x64"}[form]
    text = []
    for name, shapes in (("full", (full_a, full_b, "64x64")),):
        mems = ["memref<%sx%s, strided<[?, 1], offset: ?>>" % (s, t) for s in shapes]
        tens = ["tensor<%sx%s>" % (s, t) for s in shapes]
        maps = MAPS[form]
        attr = "" if not maps else " indexing_maps = [%s, %s, affine_map<(d0, d1, d2) -> (d0, d1)>]" % maps
        text.append("  func.func @%s(%%a: %s, %%b: %s, %%c: %s) {" % (name, mems[0], mems[1], mems[2]))
        text.append("    %%ta = bufferization.to_tensor %%a restrict : %s to %s" % (mems[0], tens[0]))
        text.append("    %%tb = bufferization.to_tensor %%b restrict : %s to %s" % (mems[1], tens[1]))
        text.append("    %%tc = bufferization.to_tensor %%c restrict writable : %s to %s" % (mems[2], tens[2]))
        out = "%tc"
        if not acc:
            text.append("    %%zero = arith.constant 0.0 : %s" % t)
            text.append("    %%z = linalg.fill ins(%%zero : %s) outs(%%tc : %s) -> %s" % (t, tens[2], tens[2]))
            out = "%z"
        text.append("    %%r = linalg.matmul%s ins(%%ta, %%tb : %s, %s) outs(%s : %s) -> %s"
                    % (attr, tens[0], tens[1], out, tens[2], tens[2]))
        text.append("    bufferization.materialize_in_destination %%r in restrict writable %%c : (%s, %s) -> ()"
                    % (tens[2], mems[2]))
        text.append("    return")
        text.append("  }")
    return "\n".join(text)


def schedule(acc):
    lines = open(os.path.join(HERE, "schedule.mlir.in"), encoding="utf-8").read().split("\n")
    lines = [l for l in lines if not l.startswith("//")]
    if acc:
        lines = [l for l in lines if not l.rstrip().endswith("// fill")]
    else:
        lines = [l.replace(" // fill", "") for l in lines]
    return "\n".join(lines)


def gpu_modules(text):
    """The gpu.modules' bodies, as one module for mlir-translate"""
    lines = text.split("\n")
    out = [l for l in lines if l.startswith("#")]
    body = []
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)gpu\.module @", lines[i])
        if m:
            j = i + 1
            while lines[j] != m.group(1) + "}":
                j += 1
            body += lines[i + 1:j]
            i = j
        i += 1
    return "\n".join(out + ["module {"] + body + ["}"]) + "\n"


def kernel_orders(text):
    """Per kernel, its arguments as the functions' (0 a, 1 b, 2 c): outlining orders them by first use"""
    orders = {}
    for m in re.finditer(r"gpu\.launch_func\s+@(\w+)::@\w+.*?args\(([^)]*)\)", text):
        orders[m.group(1)] = [int(x) for x in re.findall(r"%arg(\d)\s*:", m.group(2))]
    return orders


def wrapper(variant, form, orders, full_name, edge_name):
    """The entry point: the block's tile of C, A and B as memref descriptors (allocated, aligned, offset, 2 sizes,
    2 strides), and a call of `full` when the tile is 64 x 64, else `edge`"""
    a = {"nn": ("mul i64 %row0, %K", "%rows", "%K", "%K"),
         "nt": ("mul i64 %row0, %K", "%rows", "%K", "%K"),
         "tn": ("add i64 %row0, 0", "%K", "%rows", "%M")}[form]
    b = {"nn": ("add i64 %col0, 0", "%K", "%cols", "%N"),
         "tn": ("add i64 %col0, 0", "%K", "%cols", "%N"),
         "nt": ("mul i64 %col0, %K", "%cols", "%K", "%K")}[form]
    size = 4 if variant.startswith("f32") else 8
    waves = AMD_WAVES.get((variant[:3], form))
    lines = [
        "define void @tslang_gpumm_%s(ptr %%C, ptr readonly captures(address) %%A, ptr readonly captures(address) %%B, "
        "i32 %%m, i32 %%n, i32 %%k)%s {" % (variant, ' "tslang-amd-waves-per-eu"="%s"' % waves if waves else ""),
        "entry:",
        "  %gx = call i32 @__tslang_gpu_block_index()",
        '  %gy = call i32 @"__tslang_gpu_block_index|1"()',
        '  %gz = call i32 @"__tslang_gpu_block_index|2"()',
        "  %bx = zext i32 %gx to i64",
        "  %gy64 = zext i32 %gy to i64",
        "  %gz64 = zext i32 %gz to i64",
        "  %slab = mul nuw nsw i64 %gz64, 65535",
        "  %by = add nuw nsw i64 %slab, %gy64",
        "  %M = sext i32 %m to i64",
        "  %N = sext i32 %n to i64",
        "  %K = sext i32 %k to i64",
        "  %row0 = shl i64 %by, 6",
        "  %col0 = shl i64 %bx, 6",
        "  %rleft = sub i64 %M, %row0",
        "  %cleft = sub i64 %N, %col0",
        "  %rows = call i64 @llvm.smin.i64(i64 %rleft, i64 64)",
        "  %cols = call i64 @llvm.smin.i64(i64 %cleft, i64 64)",
        "  %rpos = icmp sgt i64 %rows, 0",
        "  %cpos = icmp sgt i64 %cols, 0",
        "  %inside = and i1 %rpos, %cpos",
        "  br i1 %inside, label %tile, label %done",
        "tile:",
        "  %aoff = " + a[0],
        "  %boff = " + b[0],
        "  %crow = mul i64 %row0, %N",
        "  %coff = add i64 %crow, %col0",
        "  %rfull = icmp eq i64 %rows, 64",
        "  %cfull = icmp eq i64 %cols, 64",
        "  %isfull = and i1 %rfull, %cfull",
        "  br i1 %isfull, label %full, label %edge",
        # a full tile whose rows all start 16 bytes aligned: the matrices' data aligned so, and their row strides
        # multiples of 16 bytes; `full` again, told so (the strides masked, the pointers assumed aligned), so that
        # its rows are read in loads of 16 bytes
        "full:",
        "  %ai = ptrtoint ptr %A to i64",
        "  %bi = ptrtoint ptr %B to i64",
        "  %ci = ptrtoint ptr %C to i64",
        "  %abi = or i64 %ai, %bi",
        "  %pi = or i64 %abi, %ci",
        "  %%lab = or i64 %%%s, %%%s" % (a[3][1:], b[3][1:]),
        "  %ls = or i64 %lab, %N",
        "  %%ls16 = mul i64 %%ls, %d" % size,
        "  %all = or i64 %pi, %ls16",
        "  %low = and i64 %all, 15",
        "  %aligned = icmp eq i64 %low, 0",
        "  br i1 %aligned, label %full16, label %full4",
        "full16:",
        "  call void @llvm.assume(i1 true) [ \"align\"(ptr %A, i64 16), \"align\"(ptr %B, i64 16), "
        "\"align\"(ptr %C, i64 16) ]",
        "  %%M16 = and i64 %%M, %d" % -(16 // size),
        "  %%N16 = and i64 %%N, %d" % -(16 // size),
        "  %%K16 = and i64 %%K, %d" % -(16 // size),
    ]
    def desc(s):
        return {
            0: "ptr %%A, ptr %%A, i64 %%aoff, i64 %s, i64 %s, i64 %s%s, i64 1" % (a[1], a[2], a[3], s),
            1: "ptr %%B, ptr %%B, i64 %%boff, i64 %s, i64 %s, i64 %s%s, i64 1" % (b[1], b[2], b[3], s),
            2: "ptr %%C, ptr %%C, i64 %%coff, i64 %%rows, i64 %%cols, i64 %%N%s, i64 1" % s,
        }
    for label, s in (("", "16"), ("full4", "")):
        args = ", ".join(desc(s)[i] for i in orders["full_kernel"])
        lines += (["%s:" % label] if label else []) + ["  call void @\"%s\"(%s)" % (full_name, args), "  br label %done"]
    lines += ["edge:",
              "  call void @\"%s\"(ptr %%C, ptr %%A, ptr %%B, i64 %%M, i64 %%N, i64 %%K, i64 %%row0, i64 %%col0)"
              % edge_name,
              "  br label %done",
              "done:", "  ret void", "}"]
    return "\n".join(lines) + "\n"


def edge(variant, form, acc, name):
    """A tile at C's right or bottom edge (up to 64 x 64), written here, not by linalg (whose masked loops are slow
    and use many registers): each thread's 8 x 8 of C as 64 sums in registers, its rows of A and columns of B
    clamped to the last ones there are (so every load is in the matrices, and with no mask), k one at a time; only
    the stores are of the elements that are in C. The same fused multiply-adds as `full`."""
    t = "float" if variant.startswith("f32") else "double"
    size = 4 if t == "float" else 8
    zero = "0.0"
    fma = "@llvm.fmuladd.%s" % ("f32" if t == "float" else "f64")
    R = range(8)
    L = []
    e = L.append
    e('define internal void @"%s"(ptr %%C, ptr readonly captures(none) %%A, ptr readonly captures(none) %%B, '
      'i64 %%M, i64 %%N, i64 %%K, i64 %%row0, i64 %%col0) {' % name)
    e("entry:")
    e("  %tx32 = call i32 @__tslang_gpu_thread_index()")
    e('  %ty32 = call i32 @"__tslang_gpu_thread_index|1"()')
    e("  %tx = zext i32 %tx32 to i64")
    e("  %ty = zext i32 %ty32 to i64")
    e("  %ty8 = shl i64 %ty, 3")
    e("  %tx8 = shl i64 %tx, 3")
    e("  %r = add i64 %row0, %ty8")
    e("  %c = add i64 %col0, %tx8")
    e("  %rin = icmp slt i64 %r, %M")
    e("  %cin = icmp slt i64 %c, %N")
    e("  %some = and i1 %rin, %cin")
    e("  br i1 %some, label %go, label %out")
    e("go:")
    e("  %mlast = sub i64 %M, 1")
    e("  %nlast = sub i64 %N, 1")
    for i in R:
        e("  %%r%d = add i64 %%r, %d" % (i, i))
        e("  %%ra%d = call i64 @llvm.smin.i64(i64 %%r%d, i64 %%mlast)" % (i, i))
        e("  %%c%d = add i64 %%c, %d" % (i, i))
        e("  %%cb%d = call i64 @llvm.smin.i64(i64 %%c%d, i64 %%nlast)" % (i, i))
    # each row of A's first element and the step between its elements over k; B's columns the same
    for i in R:
        if form == "tn":
            e("  %%pa%d = getelementptr %s, ptr %%A, i64 %%ra%d" % (i, t, i))
        else:
            e("  %%oa%d = mul i64 %%ra%d, %%K" % (i, i))
            e("  %%pa%d = getelementptr %s, ptr %%A, i64 %%oa%d" % (i, t, i))
        if form == "nt":
            e("  %%ob%d = mul i64 %%cb%d, %%K" % (i, i))
            e("  %%pb%d = getelementptr %s, ptr %%B, i64 %%ob%d" % (i, t, i))
        else:
            e("  %%pb%d = getelementptr %s, ptr %%B, i64 %%cb%d" % (i, t, i))
    sa = "%M" if form == "tn" else "1"
    sb = "1" if form == "nt" else "%N"
    if acc:
        for i in R:
            e("  %%oc%d = mul i64 %%ra%d, %%N" % (i, i))
            for j in R:
                e("  %%occ%d_%d = add i64 %%oc%d, %%cb%d" % (i, j, i, j))
                e("  %%pc%d_%d = getelementptr %s, ptr %%C, i64 %%occ%d_%d" % (i, j, t, i, j))
                e("  %%i%d_%d = load %s, ptr %%pc%d_%d, align %d" % (i, j, t, i, j, size))
    init = (lambda i, j: "%%i%d_%d" % (i, j)) if acc else (lambda i, j: zero)
    e("  %kpos = icmp sgt i64 %K, 0")
    e("  br i1 %kpos, label %loop, label %store")
    e("loop:")
    e("  %p = phi i64 [ 0, %go ], [ %pn, %loop ]")
    for i in R:
        for j in R:
            e("  %%s%d_%d = phi %s [ %s, %%go ], [ %%n%d_%d, %%loop ]" % (i, j, t, init(i, j), i, j))
    e("  %%pas = mul i64 %%p, %s" % sa)
    e("  %%pbs = mul i64 %%p, %s" % sb)
    for i in R:
        e("  %%qa%d = getelementptr %s, ptr %%pa%d, i64 %%pas" % (i, t, i))
        e("  %%a%d = load %s, ptr %%qa%d, align %d" % (i, t, i, size))
        e("  %%qb%d = getelementptr %s, ptr %%pb%d, i64 %%pbs" % (i, t, i))
        e("  %%b%d = load %s, ptr %%qb%d, align %d" % (i, t, i, size))
    for i in R:
        for j in R:
            e("  %%n%d_%d = call %s %s(%s %%a%d, %s %%b%d, %s %%s%d_%d)" % (i, j, t, fma, t, i, t, j, t, i, j))
    e("  %pn = add nuw nsw i64 %p, 1")
    e("  %more = icmp slt i64 %pn, %K")
    e("  br i1 %more, label %loop, label %store")
    e("store:")
    for i in R:
        for j in R:
            e("  %%f%d_%d = phi %s [ %s, %%go ], [ %%n%d_%d, %%loop ]" % (i, j, t, init(i, j), i, j))
    # the elements in C: rows below M, columns below N
    # (a row past M: so are the rows after it; a column past N: so are the columns after it)
    for i in R:
        if i:
            e("next%d:" % i)
        e("  %%rok%d = icmp slt i64 %%r%d, %%M" % (i, i))
        e("  br i1 %%rok%d, label %%in%d, label %%out" % (i, i))
        e("in%d:" % i)
        e("  %%sc%d = mul i64 %%r%d, %%N" % (i, i))
        after = "next%d" % (i + 1) if i < 7 else "out"
        for j in R:
            if j:
                e("at%d_%d:" % (i, j))
            e("  %%cok%d_%d = icmp slt i64 %%c%d, %%N" % (i, j, j))
            e("  br i1 %%cok%d_%d, label %%put%d_%d, label %%%s" % (i, j, i, j, after))
            e("put%d_%d:" % (i, j))
            e("  %%sd%d_%d = add i64 %%sc%d, %%c%d" % (i, j, i, j))
            e("  %%sp%d_%d = getelementptr %s, ptr %%C, i64 %%sd%d_%d" % (i, j, t, i, j))
            e("  store %s %%f%d_%d, ptr %%sp%d_%d, align %d" % (t, i, j, i, j, size))
            e("  br label %%%s" % ("at%d_%d" % (i, j + 1) if j < 7 else after))
    e("out:")
    e("  ret void")
    e("}")
    return "\n".join(L) + "\n"


def neutral(ll, variant, orders):
    """The NVVM kernels as device functions of the variant's own, their thread ids tslang's stubs, A's and B's
    pointers only read (so tslang copies a and b to the GPU and not back)"""
    names = {}
    for kernel in ("full_kernel",):
        name = ".gpumm.%s.%s" % (variant, kernel.split("_")[0])
        names[kernel] = name
        m = re.search(r"define ptx_kernel void @%s\(([^)]*)\)" % kernel, ll)
        if not m:
            sys.exit("no kernel %s in %s" % (kernel, variant))
        params = m.group(1).split(", ")
        for position, operand in enumerate(orders[kernel]):
            if operand in (0, 1):
                for at in (position * 7, position * 7 + 1):
                    params[at] = params[at].replace("ptr ", "ptr readonly captures(none) ", 1)
        # called twice (wrapper): inlined into both, else the aligned call's knowledge does not reach it
        ll = ll[:m.start()] + 'define internal void @"%s"(%s) alwaysinline' % (name, ", ".join(params)) + ll[m.end():]
    ll = ll.replace("@llvm.nvvm.read.ptx.sreg.tid.x", "@__tslang_gpu_thread_index")
    ll = ll.replace("@llvm.nvvm.read.ptx.sreg.tid.y", '@"__tslang_gpu_thread_index|1"')
    ll = re.sub(r'"nvvm\.[a-z]+"="[^"]*"', "nounwind", ll)
    left = sorted(set(re.findall(r"@llvm\.nvvm\.[\w.]+", ll)))
    if left:
        sys.exit("%s: NVVM calls with no tslang stub: %s" % (variant, ", ".join(left)))
    ll = "\n".join(l for l in ll.split("\n") if not l.startswith(("target ", "source_filename", "; ModuleID")))
    return ll, names


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bin_dir = sys.argv[1]
    tool = lambda name: os.path.join(bin_dir, name + (".exe" if os.name == "nt" else ""))
    work = tempfile.mkdtemp(prefix="gpumatmul-")
    parts = []
    for t in TYPES:
        for form in FORMS:
            for acc in (False, True):
                variant = "%s_%s%s" % (t, form, "_acc" if acc else "")
                base = os.path.join(work, variant)
                with open(base + ".mlir", "w", encoding="utf-8") as f:
                    f.write("module attributes {gpu.container_module, transform.with_named_sequence} {\n")
                    f.write(payload(t, form, acc) + "\n\n" + schedule(acc) + "\n}\n")
                run([tool("mlir-opt"), base + ".mlir", "--transform-interpreter", "--canonicalize",
                     "--one-shot-bufferize=bufferize-function-boundaries "
                     "function-boundary-type-conversion=identity-layout-map",
                     "--canonicalize", "--transform-interpreter=entry-point=map_gpu", "--cse", "--canonicalize",
                     "--lower-vector-mask", "--cse", "--canonicalize",
                     "--transform-interpreter=entry-point=lower_vectors", "--lower-vector-multi-reduction",
                     "--cse", "--canonicalize", "--transform-interpreter=entry-point=lower_vectors", "--cse",
                     "--canonicalize", "-o", base + ".v.mlir"])
                pipeline = ("builtin.module(lower-affine,canonicalize,gpu-launch-sink-index-computations,"
                            "gpu-kernel-outlining,gpu.module(convert-vector-to-scf{full-unroll=true},"
                            "convert-scf-to-cf,expand-strided-metadata,lower-affine,convert-vector-to-llvm,"
                            "convert-gpu-to-nvvm,canonicalize,cse,reconcile-unrealized-casts))")
                run([tool("mlir-opt"), base + ".v.mlir", "--pass-pipeline=" + pipeline, "-o", base + ".k.mlir"])
                kernels = open(base + ".k.mlir", encoding="utf-8").read()
                orders = kernel_orders(kernels)
                with open(base + ".kernel.mlir", "w", encoding="utf-8") as f:
                    f.write(gpu_modules(kernels))
                run([tool("mlir-translate"), "--mlir-to-llvmir", base + ".kernel.mlir", "-o", base + ".ll"])
                ll, names = neutral(open(base + ".ll", encoding="utf-8").read(), variant, orders)
                edge_name = ".gpumm.%s.edge" % variant
                ll += "\n" + wrapper(variant, form, orders, names["full_kernel"], edge_name)
                ll += "\n" + edge(variant, form, acc, edge_name)
                ll += ('\ndeclare i32 @__tslang_gpu_block_index()\ndeclare i32 @"__tslang_gpu_block_index|1"()\n'
                       'declare i32 @"__tslang_gpu_block_index|2"()\ndeclare void @llvm.assume(i1 noundef)\n')
                with open(base + ".n.ll", "w", encoding="utf-8") as f:
                    f.write(ll)
                parts.append(base + ".n.ll")

    linked = os.path.join(work, "gpumatmul.ll")
    run([tool("llvm-link"), "-S", "-o", linked] + parts)
    text = open(linked, encoding="utf-8").read()
    text = "\n".join(l for l in text.split("\n") if not l.startswith(("; ModuleID", "source_filename", "target ")))
    header = ("; gpuMatMul's kernels: made by generate.py from MLIR's linalg.matmul (schedule.mlir.in). Do not edit;\n"
              "; rerun generate.py.\n")
    with open(os.path.join(HERE, "gpumatmul.ll"), "w", encoding="utf-8", newline="\n") as f:
        f.write(header + text.lstrip("\n"))
    print("wrote", os.path.join(HERE, "gpumatmul.ll"), "from", work)


if __name__ == "__main__":
    main()
