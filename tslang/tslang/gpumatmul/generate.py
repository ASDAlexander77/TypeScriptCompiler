"""gpuMatMul's kernels (docs/gpu.md), written here in LLVM IR (and for the forms not in STAGED made from MLIR's
linalg.matmul) and checked in as gpumatmul.ll, which tslang carries (embed.cmake) and gpu.cpp links into a kernel
that calls gpuMatMul. Run by hand, with the tools of the LLVM tslang builds with (no NVPTX backend needed: this
writes LLVM IR; llvm-link, and mlir-opt and mlir-translate for linalg's tiles):

    python generate.py <llvm bin dir>        e.g. python generate.py I:/TypeScriptCompiler/3rdParty/llvm/x64/release/bin

Per element type (f32, f64), form (nn: A·B, nt: A·Bᵀ, tn: Aᵀ·B) and accumulate (C += A·B) or not (C = A·B):

  0. for STAGED's forms (all of them), staged(): a block's whole 64 x 64 tile of C through shared memory, in place
     of 1 and 2's `full`;
  1. otherwise a linalg function on a block's whole tile of C, `full` (64 x 64), tiled, vectorized and mapped to 8 x 8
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
     5080 a·b 17 -> 24 TFLOPS at 4096³), and otherwise;
  4. the entry point `tslang_gpumm_<T>_small_<form>[_acc]`, for C of few rows (small()): blocks of 256 threads
     that split k between them and add their sums up in shared memory, written here in LLVM IR.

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
# The small kernel (small()), which gpuMatMul launches for few rows of C (MLIRGenAccessCall.cpp, whose
# gpuMatMulSmallShape has the columns and rows): per form, its block's (k slices, columns, rows of C, lanes along k),
# slices x columns = SMALL_THREADS. Measured on an RTX 5080 (check.py time): 16 rows beat 8 and 32 for a·b and aT·b,
# 8 for a·bT; its loop unrolled 4 times (2 and 8 were slower)
SMALL_THREADS = 256
SMALL = {"nn": (8, 32, 16, False), "tn": (8, 32, 16, False), "nt": (32, 8, 8, True)}
SMALL_UNROLL = 4
# the loop's metadata, numbered past the MLIR part's
SMALL_LOOP_MD = 9000
# The staged tile kernel (staged()), a block's whole 64 x 64 tile in place of linalg's `full` for these variants:
# steps of STAGE_K of k, A's and B's for the step copied to shared memory by the whole block, laid out along C's rows
# and columns, which the threads then read
STAGED = {(t, form) for t in TYPES for form in FORMS}
STAGE_K = 16
STAGED_LOOP_MD = 9002
# the step's loop over its STAGE_K products is unrolled fully, but this many times on Intel's GPUs (gpu.cpp,
# "tslang-intel-loop-unroll"): fully unrolled, Intel's compiler loads the shared memory of all 16 ahead and spills
# (a Core Ultra 9 285K's GPU 0.06 TFLOPS, 0.12 at 2); on the RTX 5080 2 is 4-9% slower at 1024^3
INTEL_STAGE_UNROLL = 2
# the tiles' subgroup on Intel's GPUs (gpu.cpp, "tslang-intel-sub-group-size"): at tslang's 16 a value of each lane
# takes two of a thread's 128 registers, and the tiles' 64 sums spilled to memory (0.01 TFLOPS); at 8, one
INTEL_SUB_GROUP = 8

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


def wrapper(variant, form, orders, full_name, edge_name, staged_name=None):
    """The entry point: the block's tile of C, A and B as memref descriptors (allocated, aligned, offset, 2 sizes,
    2 strides), and a call of `full` when the tile is 64 x 64 (of staged()'s `staged_name`16 or 4 for STAGED's
    variants), else `edge`"""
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
        "i32 %%m, i32 %%n, i32 %%k)%s \"tslang-intel-sub-group-size\"=\"%d\" {"
        % (variant, ' "tslang-amd-waves-per-eu"="%s"' % waves if waves else "", INTEL_SUB_GROUP),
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
        if staged_name:
            call = ("  call void @\"%s%s\"(ptr %%C, ptr %%A, ptr %%B, i64 %%M, i64 %%N, i64 %%K, i64 %%row0, i64 %%col0)"
                    % (staged_name, s or "4"))
        else:
            call = "  call void @\"%s\"(%s)" % (full_name, ", ".join(desc(s)[i] for i in orders["full_kernel"]))
        lines += (["%s:" % label] if label else []) + [call, "  br label %done"]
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


def staged(variant, form, acc, name):
    """A block's whole 64 x 64 tile of C, written here (STAGED's variants, in place of `full`): `name`16, whose rows
    all start 16 bytes aligned, and `name`4, any. k in steps of STAGE_K: the block copies the step's 64 x STAGE_K of A
    and of B to shared memory, each along C's rows and columns (an operand along k transposed: a·bT's B, a·b's and
    a·bT's A), in loads of 16 bytes that cover whole 32-byte sectors, then each thread reads its 8 rows and 8 columns
    there and adds the products to its 8 x 8 of C in registers; two buffers, the next step's loads made before the
    products and stored after them, one barrier a step. The rest of k (below a step), one at a time from A and B."""
    t = "float" if variant.startswith("f32") else "double"
    size = 4 if t == "float" else 8
    fma = "@llvm.fmuladd.%s" % ("f32" if t == "float" else "f64")
    V = 16 // size                 # elements in 16 bytes
    G = 8 // V                     # a thread's vectors over its 8 rows (columns)
    KT = STAGE_K
    SR = 64 + V                    # a shared row: 64 elements, then padding (rows stay 16-byte aligned)
    tile = KT * SR
    count = 4 * tile               # two buffers of A's and B's
    log = lambda x: x.bit_length() - 1
    vt = "<%d x %s>" % (V, t)
    shared = '@"__tslang_gpu_shared|gpumm_staged_%s|%d|%d"' % (variant, size, count)
    R = range(8)
    # a thread's rows (columns) of the tile: vector g of its 8, element e: g * 8V + (ty or tx) * V + e (8 threads
    # reading 16 bytes each meet every bank once)
    offs = [(i // V, i % V) for i in R]
    # per operand: along k (rows of the operand are along k), its matrix's row stride, the tile's first row
    # (column) of C
    ops = {
        "a": (form != "tn", "%M" if form == "tn" else "%K", "%row0", "%A"),
        "b": (form == "nt", "%K" if form == "nt" else "%N", "%col0", "%B"),
    }
    NVT = KT // V                  # vectors a thread copies per operand and step (64 * KT / V / 64)
    out = []
    for aligned in (True, False):
        ga = 16 if aligned else size
        L = []
        e = L.append
        e('define internal void @"%s%s"(ptr %%C, ptr readonly captures(none) %%A, ptr readonly captures(none) %%B, '
          'i64 %%M, i64 %%N, i64 %%K, i64 %%row0, i64 %%col0) "tslang-intel-loop-unroll"="%d" {'
          % (name, "16" if aligned else "4", INTEL_STAGE_UNROLL))
        e("entry:")
        e("  %tx32 = call i32 @__tslang_gpu_thread_index()")
        e('  %ty32 = call i32 @"__tslang_gpu_thread_index|1"()')
        e("  %tx = zext i32 %tx32 to i64")
        e("  %ty = zext i32 %ty32 to i64")
        e("  %ty8 = shl i64 %ty, 3")
        e("  %t = add i64 %ty8, %tx")
        e("  %%txv = mul i64 %%tx, %d" % V)
        e("  %%tyv = mul i64 %%ty, %d" % V)
        e("  %%header = call ptr %s()" % shared)
        e("  %shared = load ptr, ptr %header")
        # the copy: thread t's vectors i, v = t + 64 i of the step's 64 * KT / V
        for x, (along_k, ld, base, ptr) in ops.items():
            if along_k:
                # KT / V vectors per row of the operand (a row or column of C's), q its row, kq its vector along k
                VR = KT // V
                e("  %%%s_kq = and i64 %%t, %d" % (x, VR - 1))
                e("  %%%s_q0 = lshr i64 %%t, %d" % (x, log(VR)))
                e("  %%%s_kqv = mul i64 %%%s_kq, %d" % (x, x, V))
                for i in range(NVT):
                    e("  %%%s_q%d = add i64 %%%s_q0, %d" % (x, i + 1, x, 64 * i // VR))
                    e("  %%%s_r%d = add i64 %s, %%%s_q%d" % (x, i, base, x, i + 1))
                    e("  %%%s_o%d = mul i64 %%%s_r%d, %s" % (x, i, x, i, ld))
                    e("  %%%s_oo%d = add i64 %%%s_o%d, %%%s_kqv" % (x, i, x, i, x))
                    e("  %%%s_g%d = getelementptr %s, ptr %s, i64 %%%s_oo%d" % (x, i, t, ptr, x, i))
                    for v in range(V):
                        # shared (kq V + v) SR + q
                        e("  %%%s_k%d_%d = add i64 %%%s_kqv, %d" % (x, i, v, x, v))
                        e("  %%%s_ks%d_%d = mul i64 %%%s_k%d_%d, %d" % (x, i, v, x, i, v, SR))
                        e("  %%%s_s%d_%d = add i64 %%%s_ks%d_%d, %%%s_q%d" % (x, i, v, x, i, v, x, i + 1))
                e("  %%%s_step = add i64 0, %d" % (x, KT))
            else:
                # 64 / V vectors per row of k, kr its row, cq its vector along C's rows (columns)
                VC = 64 // V
                e("  %%%s_cq = and i64 %%t, %d" % (x, VC - 1))
                e("  %%%s_kr0 = lshr i64 %%t, %d" % (x, log(VC)))
                e("  %%%s_cqv = mul i64 %%%s_cq, %d" % (x, x, V))
                e("  %%%s_c = add i64 %s, %%%s_cqv" % (x, base, x))
                for i in range(NVT):
                    e("  %%%s_kr%d = add i64 %%%s_kr0, %d" % (x, i + 1, x, 64 * i // VC))
                    e("  %%%s_o%d = mul i64 %%%s_kr%d, %s" % (x, i, x, i + 1, ld))
                    e("  %%%s_oo%d = add i64 %%%s_o%d, %%%s_c" % (x, i, x, i, x))
                    e("  %%%s_g%d = getelementptr %s, ptr %s, i64 %%%s_oo%d" % (x, i, t, ptr, x, i))
                    e("  %%%s_ks%d = mul i64 %%%s_kr%d, %d" % (x, i, x, i + 1, SR))
                    e("  %%%s_s%d = add i64 %%%s_ks%d, %%%s_cqv" % (x, i, x, i, x))
                e("  %%%s_step = mul i64 %s, %d" % (x, ld, KT))
        # the thread's 8 rows of A and columns of B for the rest of k, and its rows and columns of C
        for i in R:
            g, v = offs[i]
            e("  %%ro%d = add i64 %%tyv, %d" % (i, g * 8 * V + v))
            e("  %%co%d = add i64 %%txv, %d" % (i, g * 8 * V + v))
            e("  %%ri%d = add i64 %%row0, %%ro%d" % (i, i))
            e("  %%ci%d = add i64 %%col0, %%co%d" % (i, i))
            if form == "tn":
                e("  %%pa%d = getelementptr %s, ptr %%A, i64 %%ri%d" % (i, t, i))
            else:
                e("  %%oa%d = mul i64 %%ri%d, %%K" % (i, i))
                e("  %%pa%d = getelementptr %s, ptr %%A, i64 %%oa%d" % (i, t, i))
            if form == "nt":
                e("  %%ob%d = mul i64 %%ci%d, %%K" % (i, i))
                e("  %%pb%d = getelementptr %s, ptr %%B, i64 %%ob%d" % (i, t, i))
            else:
                e("  %%pb%d = getelementptr %s, ptr %%B, i64 %%ci%d" % (i, t, i))
        for i in R:
            e("  %%cr%d = mul i64 %%ri%d, %%N" % (i, i))
            for g in range(G):
                e("  %%cc%d_%d = add i64 %%cr%d, %%ci%d" % (i, g, i, g * V))
                e("  %%pc%d_%d = getelementptr %s, ptr %%C, i64 %%cc%d_%d" % (i, g, t, i, g))
        if acc:
            for i in R:
                for g in range(G):
                    e("  %%ic%d_%d = load %s, ptr %%pc%d_%d, align %d" % (i, g, vt, i, g, ga))
                    for v in range(V):
                        e("  %%i%d_%d = extractelement %s %%ic%d_%d, i64 %d" % (i, g * V + v, vt, i, g, v))
        init = (lambda i, j: "%%i%d_%d" % (i, j)) if acc else (lambda i, j: "0.0")

        def copy_load(tag, kt):
            """the step kt's vectors loaded"""
            for x, (along_k, ld, base, ptr) in ops.items():
                e("  %%%s_d%s = mul i64 %s, %%%s_step" % (x, tag, kt, x))
                for i in range(NVT):
                    e("  %%%s_p%s_%d = getelementptr %s, ptr %%%s_g%d, i64 %%%s_d%s" % (x, tag, i, t, x, i, x, tag))
                    e("  %%%s_v%s_%d = load %s, ptr %%%s_p%s_%d, align %d" % (x, tag, i, vt, x, tag, i, ga))

        def copy_store(tag, buffer):
            """the vectors loaded stored to shared memory, buffer's (an i64 0 or 1)"""
            e("  %%sb%s = mul i64 %s, %d" % (tag, buffer, 2 * tile))
            for x, (along_k, ld, base, ptr) in ops.items():
                e("  %%%s_sb%s = add i64 %%sb%s, %d" % (x, tag, tag, 0 if x == "a" else tile))
                for i in range(NVT):
                    if along_k:
                        for v in range(V):
                            e("  %%%s_e%s_%d_%d = extractelement %s %%%s_v%s_%d, i64 %d" % (x, tag, i, v, vt, x, tag, i, v))
                            e("  %%%s_x%s_%d_%d = add i64 %%%s_sb%s, %%%s_s%d_%d" % (x, tag, i, v, x, tag, x, i, v))
                            e("  %%%s_y%s_%d_%d = getelementptr %s, ptr %%shared, i64 %%%s_x%s_%d_%d"
                              % (x, tag, i, v, t, x, tag, i, v))
                            e("  store %s %%%s_e%s_%d_%d, ptr %%%s_y%s_%d_%d, align %d" % (t, x, tag, i, v, x, tag, i, v, size))
                    else:
                        e("  %%%s_x%s_%d = add i64 %%%s_sb%s, %%%s_s%d" % (x, tag, i, x, tag, x, i))
                        e("  %%%s_y%s_%d = getelementptr %s, ptr %%shared, i64 %%%s_x%s_%d" % (x, tag, i, t, x, tag, i))
                        e("  store %s %%%s_v%s_%d, ptr %%%s_y%s_%d, align 16" % (vt, x, tag, i, x, tag, i))

        e("  %%T = lshr i64 %%K, %d" % log(KT))
        e("  %Tlast = add i64 %T, -1")
        e("  %tpos = icmp sgt i64 %T, 0")
        e("  br i1 %tpos, label %first, label %rest")
        e("first:")
        copy_load("f", "0")
        copy_store("f", "0")
        e("  call void @__tslang_gpu_barrier()")
        e("  br label %step")
        # a step: the next step's loads (the last step loads itself again: no branch), the products from this
        # step's buffer, the loads stored to the other, the barrier
        e("step:")
        e("  %kt = phi i64 [ 0, %first ], [ %ktn, %stepped ]")
        for i in R:
            for j in R:
                e("  %%s%d_%d = phi %s [ %s, %%first ], [ %%n%d_%d, %%stepped ]" % (i, j, t, init(i, j), i, j))
        e("  %ktn = add nuw nsw i64 %kt, 1")
        e("  %knext = call i64 @llvm.smin.i64(i64 %ktn, i64 %Tlast)")
        copy_load("n", "%knext")
        e("  %buf = and i64 %kt, 1")
        e("  %%abase = mul i64 %%buf, %d" % (2 * tile))
        e("  %%bbase = add i64 %%abase, %d" % tile)
        e("  %ab = add i64 %abase, %tyv")
        e("  %bb = add i64 %bbase, %txv")
        e("  br label %inner")
        e("inner:")
        e("  %kk = phi i64 [ 0, %step ], [ %kkn, %inner ]")
        for i in R:
            for j in R:
                e("  %%k%d_%d = phi %s [ %%s%d_%d, %%step ], [ %%n%d_%d, %%inner ]" % (i, j, t, i, j, i, j))
        e("  %%kks = mul i64 %%kk, %d" % SR)
        for x, b in (("a", "%ab"), ("b", "%bb")):
            e("  %%%sk = add i64 %s, %%kks" % (x, b))
            for g in range(G):
                e("  %%%sx%d = add i64 %%%sk, %d" % (x, g, x, g * 8 * V))
                e("  %%%sy%d = getelementptr %s, ptr %%shared, i64 %%%sx%d" % (x, g, t, x, g))
                e("  %%%sw%d = load %s, ptr %%%sy%d, align 16" % (x, g, vt, x, g))
                for v in range(V):
                    e("  %%%s%d = extractelement %s %%%sw%d, i64 %d" % (x, g * V + v, vt, x, g, v))
        for i in R:
            for j in R:
                e("  %%n%d_%d = call %s %s(%s %%a%d, %s %%b%d, %s %%k%d_%d)" % (i, j, t, fma, t, i, t, j, t, i, j))
        e("  %kkn = add nuw nsw i64 %kk, 1")
        e("  %%kmore = icmp ult i64 %%kkn, %d" % KT)
        e("  br i1 %%kmore, label %%inner, label %%stepped, !llvm.loop !%d" % STAGED_LOOP_MD)
        e("stepped:")
        e("  %nbuf = xor i64 %buf, 1")
        copy_store("n", "%nbuf")
        e("  call void @__tslang_gpu_barrier()")
        e("  %tmore = icmp slt i64 %ktn, %T")
        e("  br i1 %tmore, label %step, label %rest")
        # the rest of k, one at a time
        e("rest:")
        for i in R:
            for j in R:
                e("  %%u%d_%d = phi %s [ %s, %%entry ], [ %%n%d_%d, %%stepped ]" % (i, j, t, init(i, j), i, j))
        e("  %%k0 = shl i64 %%T, %d" % log(KT))
        e("  %kleft = icmp slt i64 %k0, %K")
        e("  br i1 %kleft, label %one, label %store")
        e("one:")
        e("  %p = phi i64 [ %k0, %rest ], [ %pn, %one ]")
        for i in R:
            for j in R:
                e("  %%w%d_%d = phi %s [ %%u%d_%d, %%rest ], [ %%m%d_%d, %%one ]" % (i, j, t, i, j, i, j))
        e("  %%pas = mul i64 %%p, %s" % ("%M" if form == "tn" else "1"))
        e("  %%pbs = mul i64 %%p, %s" % ("1" if form == "nt" else "%N"))
        for i in R:
            e("  %%qa%d = getelementptr %s, ptr %%pa%d, i64 %%pas" % (i, t, i))
            e("  %%oa_%d = load %s, ptr %%qa%d, align %d" % (i, t, i, size))
            e("  %%qb%d = getelementptr %s, ptr %%pb%d, i64 %%pbs" % (i, t, i))
            e("  %%ob_%d = load %s, ptr %%qb%d, align %d" % (i, t, i, size))
        for i in R:
            for j in R:
                e("  %%m%d_%d = call %s %s(%s %%oa_%d, %s %%ob_%d, %s %%w%d_%d)" % (i, j, t, fma, t, i, t, j, t, i, j))
        e("  %pn = add nuw nsw i64 %p, 1")
        e("  %pmore = icmp slt i64 %pn, %K")
        e("  br i1 %pmore, label %one, label %store")
        e("store:")
        for i in R:
            for j in R:
                e("  %%f%d_%d = phi %s [ %%u%d_%d, %%rest ], [ %%m%d_%d, %%one ]" % (i, j, t, i, j, i, j))
        for i in R:
            for g in range(G):
                prev = "poison"
                for v in range(V):
                    e("  %%z%d_%d_%d = insertelement %s %s, %s %%f%d_%d, i64 %d"
                      % (i, g, v, vt, prev, t, i, g * V + v, v))
                    prev = "%%z%d_%d_%d" % (i, g, v)
                e("  store %s %s, ptr %%pc%d_%d, align %d" % (vt, prev, i, g, ga))
        e("  ret void")
        e("}")
        out.append("\n".join(L))
    out.append("declare ptr %s()" % shared)
    out.append("!%d = distinct !{!%d, !%d}" % (STAGED_LOOP_MD, STAGED_LOOP_MD, STAGED_LOOP_MD + 1))
    out.append('!%d = !{!"llvm.loop.unroll.full"}' % (STAGED_LOOP_MD + 1))
    return "\n".join(out) + "\n"


def small_name(variant):
    """`small_<form>` for the variant `<T>_<form>[_acc]`"""
    t, rest = variant.split("_", 1)
    return "%s_small_%s" % (t, rest)


def small(variant, form, acc):
    """The entry point `tslang_gpumm_<T>_small_<form>[_acc]` for C of few rows (m below 64, where the tiles leave
    the GPU mostly idle): blocks of SMALL_THREADS threads on a grid of ceil(n / columns) x ceil(m / rows), each
    block `rows` rows by `columns` columns of C, its threads `columns` x `slices`: each thread sums every
    `slices`-th step of k from its slice's first, for its column and the block's rows (clamped, as edge()'s), then
    the block adds its slices' sums up in shared memory, in the slices' order (the same result every run), and
    writes the elements that are in C."""
    t = "float" if variant.startswith("f32") else "double"
    size = 4 if t == "float" else 8
    fma = "@llvm.fmuladd.%s" % ("f32" if t == "float" else "f64")
    # (a·bT: a warp's lanes along k, which b's rows are along; else along C's columns)
    S, CW, RW, along_k = SMALL[form]
    assert S * CW == SMALL_THREADS
    log = lambda x: x.bit_length() - 1
    rows = range(RW)
    count = S * RW * CW
    shared = '@"__tslang_gpu_shared|gpumm_%s|%d|%d"' % (small_name(variant), size, count)
    L = []
    e = L.append
    e("define void @tslang_gpumm_%s(ptr %%C, ptr readonly captures(address) %%A, ptr readonly captures(address) %%B, "
      "i32 %%m, i32 %%n, i32 %%k) {" % small_name(variant))
    e("entry:")
    e("  %tid32 = call i32 @__tslang_gpu_thread_index()")
    e("  %bx32 = call i32 @__tslang_gpu_block_index()")
    e('  %by32 = call i32 @"__tslang_gpu_block_index|1"()')
    e("  %tid = zext i32 %tid32 to i64")
    e("  %bx = zext i32 %bx32 to i64")
    e("  %by = zext i32 %by32 to i64")
    e("  %M = sext i32 %m to i64")
    e("  %N = sext i32 %n to i64")
    e("  %K = sext i32 %k to i64")
    if along_k:
        e("  %%s = and i64 %%tid, %d" % (S - 1))
        e("  %%c = lshr i64 %%tid, %d" % log(S))
    else:
        e("  %%c = and i64 %%tid, %d" % (CW - 1))
        e("  %%s = lshr i64 %%tid, %d" % log(CW))
    e("  %%col0 = shl i64 %%bx, %d" % log(CW))
    e("  %col = add i64 %col0, %c")
    e("  %nlast = sub i64 %N, 1")
    e("  %colc = call i64 @llvm.smin.i64(i64 %col, i64 %nlast)")
    e("  %%row0 = shl i64 %%by, %d" % log(RW))
    e("  %mlast = sub i64 %M, 1")
    for r in rows:
        e("  %%r%d = add i64 %%row0, %d" % (r, r))
        e("  %%ra%d = call i64 @llvm.smin.i64(i64 %%r%d, i64 %%mlast)" % (r, r))
        if form == "tn":
            e("  %%pa%d = getelementptr %s, ptr %%A, i64 %%ra%d" % (r, t, r))
        else:
            e("  %%oa%d = mul i64 %%ra%d, %%K" % (r, r))
            e("  %%pa%d = getelementptr %s, ptr %%A, i64 %%oa%d" % (r, t, r))
    if form == "nt":
        e("  %ob = mul i64 %colc, %K")
        e("  %%pb = getelementptr %s, ptr %%B, i64 %%ob" % t)
    else:
        e("  %%pb = getelementptr %s, ptr %%B, i64 %%colc" % t)
    sa = "%M" if form == "tn" else "1"
    sb = "1" if form == "nt" else "%N"
    # the rows the block has (M - row0, at most RW), rounded up to a power of two: a loop for that many (rows past
    # M add nothing up: with number's slow arithmetic, 16 rows for a 1-row product took 10 times as long)
    widths = [1 << i for i in range(log(RW) + 1)]
    e("  %%header = call ptr %s()" % shared)
    e("  %shared = load ptr, ptr %header")
    e("  %%sbase = mul i64 %%s, %d" % (RW * CW))
    e("  %sc = add i64 %sbase, %c")
    e("  %left = sub i64 %M, %row0")
    e("  %kin = icmp slt i64 %s, %K")
    for w in widths[:-1]:
        e("  %%fits%d = icmp sle i64 %%left, %d" % (w, w))
        e("  br i1 %%fits%d, label %%rows%d, label %%over%d" % (w, w, w))
        e("over%d:" % w)
    e("  br label %%rows%d" % RW)
    for w in widths:
        e("rows%d:" % w)
        e("  br i1 %%kin, label %%loop%d, label %%sums%d" % (w, w))
        e("loop%d:" % w)
        e("  %%p%d = phi i64 [ %%s, %%rows%d ], [ %%pn%d, %%loop%d ]" % (w, w, w, w))
        for r in range(w):
            e("  %%s%d_%d = phi %s [ 0.0, %%rows%d ], [ %%n%d_%d, %%loop%d ]" % (w, r, t, w, w, r, w))
        e("  %%pbs%d = mul i64 %%p%d, %s" % (w, w, sb))
        e("  %%qb%d = getelementptr %s, ptr %%pb, i64 %%pbs%d" % (w, t, w))
        e("  %%b%d = load %s, ptr %%qb%d, align %d" % (w, t, w, size))
        e("  %%pas%d = mul i64 %%p%d, %s" % (w, w, sa))
        for r in range(w):
            e("  %%qa%d_%d = getelementptr %s, ptr %%pa%d, i64 %%pas%d" % (w, r, t, r, w))
            e("  %%a%d_%d = load %s, ptr %%qa%d_%d, align %d" % (w, r, t, w, r, size))
            e("  %%n%d_%d = call %s %s(%s %%a%d_%d, %s %%b%d, %s %%s%d_%d)" % (w, r, t, fma, t, w, r, t, w, t, w, r))
        e("  %%pn%d = add nuw nsw i64 %%p%d, %d" % (w, w, S))
        e("  %%more%d = icmp slt i64 %%pn%d, %%K" % (w, w))
        e("  br i1 %%more%d, label %%loop%d, label %%sums%d, !llvm.loop !%d" % (w, w, w, SMALL_LOOP_MD))
        # the thread's sums in shared memory: slice s's at s * rows * columns + row * columns + column
        e("sums%d:" % w)
        for r in range(w):
            e("  %%f%d_%d = phi %s [ 0.0, %%rows%d ], [ %%n%d_%d, %%loop%d ]" % (w, r, t, w, w, r, w))
        for r in range(w):
            e("  %%sx%d_%d = add i64 %%sc, %d" % (w, r, r * CW))
            e("  %%sp%d_%d = getelementptr %s, ptr %%shared, i64 %%sx%d_%d" % (w, r, t, w, r))
            e("  store %s %%f%d_%d, ptr %%sp%d_%d, align %d" % (t, w, r, w, r, size))
        e("  br label %reduce")
    e("reduce:")
    e("  call void @__tslang_gpu_barrier()")
    # element `row * columns + column` of the block's: thread (element mod SMALL_THREADS) adds up its slices, in order
    elements = RW * CW
    rounds = (elements + SMALL_THREADS - 1) // SMALL_THREADS
    e("  br label %add0")
    for j in range(rounds):
        e("add%d:" % j)
        e("  %%x%d = add i64 %%tid, %d" % (j, j * SMALL_THREADS))
        e("  %%mine%d = icmp ult i64 %%x%d, %d" % (j, j, elements))
        e("  br i1 %%mine%d, label %%sum%d, label %%done" % (j, j))
        e("sum%d:" % j)
        for s in range(S):
            e("  %%lx%d_%d = add i64 %%x%d, %d" % (j, s, j, s * elements))
            e("  %%lp%d_%d = getelementptr %s, ptr %%shared, i64 %%lx%d_%d" % (j, s, t, j, s))
            e("  %%l%d_%d = load %s, ptr %%lp%d_%d, align %d" % (j, s, t, j, s, size))
            if s:
                e("  %%v%d_%d = fadd %s %s, %%l%d_%d" % (j, s, t, "%%v%d_%d" % (j, s - 1) if s > 1 else "%%l%d_0" % j, j, s))
        e("  %%orow%d = lshr i64 %%x%d, %d" % (j, j, log(CW)))
        e("  %%ocol%d = and i64 %%x%d, %d" % (j, j, CW - 1))
        e("  %%erow%d = add i64 %%row0, %%orow%d" % (j, j))
        e("  %%ccol%d = add i64 %%col0, %%ocol%d" % (j, j))
        e("  %%rok%d = icmp slt i64 %%erow%d, %%M" % (j, j))
        e("  %%cok%d = icmp slt i64 %%ccol%d, %%N" % (j, j))
        e("  %%ok%d = and i1 %%rok%d, %%cok%d" % (j, j, j))
        after = "add%d" % (j + 1) if j + 1 < rounds else "done"
        e("  br i1 %%ok%d, label %%put%d, label %%%s" % (j, j, after))
        e("put%d:" % j)
        e("  %%oc%d = mul i64 %%erow%d, %%N" % (j, j))
        e("  %%occ%d = add i64 %%oc%d, %%ccol%d" % (j, j, j))
        e("  %%pc%d = getelementptr %s, ptr %%C, i64 %%occ%d" % (j, t, j))
        last = "%%v%d_%d" % (j, S - 1) if S > 1 else "%%l%d_0" % j
        if acc:
            e("  %%old%d = load %s, ptr %%pc%d, align %d" % (j, t, j, size))
            e("  %%total%d = fadd %s %%old%d, %s" % (j, t, j, last))
            last = "%%total%d" % j
        e("  store %s %s, ptr %%pc%d, align %d" % (t, last, j, size))
        e("  br label %%%s" % after)
    e("done:")
    e("  ret void")
    e("}")
    e("declare ptr %s()" % shared)
    e("!%d = distinct !{!%d, !%d}" % (SMALL_LOOP_MD, SMALL_LOOP_MD, SMALL_LOOP_MD + 1))
    e('!%d = !{!"llvm.loop.unroll.count", i32 %d}' % (SMALL_LOOP_MD + 1, SMALL_UNROLL))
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
                edge_name = ".gpumm.%s.edge" % variant
                if (t, form) in STAGED:
                    staged_name = ".gpumm.%s.staged" % variant
                    ll = wrapper(variant, form, None, None, edge_name, staged_name)
                    ll += "\n" + staged(variant, form, acc, staged_name)
                    # (what linalg's part declares otherwise)
                    ty = "float" if t == "f32" else "double"
                    ll += ('\ndeclare i32 @__tslang_gpu_thread_index()\ndeclare i32 @"__tslang_gpu_thread_index|1"()\n'
                           'declare i64 @llvm.smin.i64(i64, i64)\ndeclare %s @llvm.fmuladd.%s(%s, %s, %s)\n'
                           % (ty, t, ty, ty, ty))
                else:
                    ll = linalg_full(tool, base, variant, t, form, acc, edge_name)
                ll += "\n" + edge(variant, form, acc, edge_name)
                ll += "\n" + small(variant, form, acc)
                ll += ('\ndeclare i32 @__tslang_gpu_block_index()\ndeclare i32 @"__tslang_gpu_block_index|1"()\n'
                       'declare i32 @"__tslang_gpu_block_index|2"()\ndeclare void @llvm.assume(i1 noundef)\n'
                       'declare void @__tslang_gpu_barrier()\n')
                with open(base + ".n.ll", "w", encoding="utf-8") as f:
                    f.write(ll)
                parts.append(base + ".n.ll")

    linked = os.path.join(work, "gpumatmul.ll")
    run([tool("llvm-link"), "-S", "-o", linked] + parts)
    text = open(linked, encoding="utf-8").read()
    text = "\n".join(l for l in text.split("\n") if not l.startswith(("; ModuleID", "source_filename", "target ")))
    header = ("; gpuMatMul's kernels: made by generate.py (staged tiles, edge tiles and the small kernel written there,\n"
              "; other tiles from MLIR's linalg.matmul, schedule.mlir.in). Do not edit; rerun generate.py.\n")
    with open(os.path.join(HERE, "gpumatmul.ll"), "w", encoding="utf-8", newline="\n") as f:
        f.write(header + text.lstrip("\n"))
    print("wrote", os.path.join(HERE, "gpumatmul.ll"), "from", work)


def linalg_full(tool, base, variant, t, form, acc, edge_name):
    """The variant's entry point whose full tiles are linalg's `full` (schedule.mlir.in), as LLVM IR"""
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
    return ll + "\n" + wrapper(variant, form, orders, names["full_kernel"], edge_name)


if __name__ == "__main__":
    main()
