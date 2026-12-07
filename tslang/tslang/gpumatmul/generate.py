"""gpuMatMul's kernels (docs/gpu.md), made from MLIR's linalg.matmul and checked in as gpumatmul.ll, which tslang
carries (embed.cmake) and gpu.cpp links into a kernel that calls gpuMatMul. Run by hand, with the MLIR tools of the
LLVM tslang builds with (no NVPTX backend needed: this writes LLVM IR):

    python generate.py <llvm bin dir>        e.g. python generate.py I:/TypeScriptCompiler/3rdParty/llvm/x64/release/bin

Per element type (f32, f64), form (nn: A·B, nt: A·Bᵀ, tn: Aᵀ·B) and accumulate (C += A·B) or not (C = A·B):

  1. two linalg functions on a block's tile of C, `full` (64 x 64) and `edge` (up to 64 x 64), tiled, vectorized and
     mapped to 8 x 8 threads by schedule.mlir.in, bufferized, their vectors lowered, outlined as GPU kernels and
     converted to NVVM, then to LLVM IR;
  2. the kernels made device functions of the variant's own (internal), their thread ids tslang's stubs
     (`__tslang_gpu_thread_index` and its `|1`), which gpu.cpp lowers for NVIDIA, AMD and Intel alike;
  3. the entry point `tslang_gpumm_<T>_<form>[_acc](ptr C, ptr A, ptr B, i32 m, i32 n, i32 k)`: called by every
     thread of a block of 8 x 8 on a grid of ceil(n / 64) x min(ceil(m / 64), 65535) x ceil(ceil(m / 64) / 65535)
     blocks (x over C's columns, y over its rows, z over slabs of 65535 rows of tiles: a CUDA grid's y and z are
     65535 blocks at most), it takes its block's tile (`__tslang_gpu_block_index`: row z * 65535 + y, column x) and
     calls `full` or `edge` on it. (No division there: one cost a·b a quarter of its speed on NVIDIA and over half
     on AMD.)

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
    """The two functions on a tile: memrefs of a row stride of their own (the matrices' rows), elements contiguous"""
    full_a = {"nn": "64x?", "nt": "64x?", "tn": "?x64"}[form]
    full_b = {"nn": "?x64", "nt": "64x?", "tn": "?x64"}[form]
    text = []
    for name, shapes in (("full", (full_a, full_b, "64x64")), ("edge", ("?x?", "?x?", "?x?"))):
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
    lines = [
        "define void @tslang_gpumm_%s(ptr %%C, ptr readonly captures(none) %%A, ptr readonly captures(none) %%B, "
        "i32 %%m, i32 %%n, i32 %%k) {" % variant,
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
    ]
    desc = {
        0: "ptr %%A, ptr %%A, i64 %%aoff, i64 %s, i64 %s, i64 %s, i64 1" % (a[1], a[2], a[3]),
        1: "ptr %%B, ptr %%B, i64 %%boff, i64 %s, i64 %s, i64 %s, i64 1" % (b[1], b[2], b[3]),
        2: "ptr %C, ptr %C, i64 %coff, i64 %rows, i64 %cols, i64 %N, i64 1",
    }
    for label, kernel, name in (("full", "full_kernel", full_name), ("edge", "edge_kernel", edge_name)):
        args = ", ".join(desc[i] for i in orders[kernel])
        lines += ["%s:" % label, "  call void @\"%s\"(%s)" % (name, args), "  br label %done"]
    lines += ["done:", "  ret void", "}"]
    return "\n".join(lines) + "\n"


def neutral(ll, variant, orders):
    """The NVVM kernels as device functions of the variant's own, their thread ids tslang's stubs, A's and B's
    pointers only read (so tslang copies a and b to the GPU and not back)"""
    names = {}
    for kernel in ("full_kernel", "edge_kernel"):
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
        ll = ll[:m.start()] + 'define internal void @"%s"(%s)' % (name, ", ".join(params)) + ll[m.end():]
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
                ll += "\n" + wrapper(variant, form, orders, names["full_kernel"], names["edge_kernel"])
                ll += ('\ndeclare i32 @__tslang_gpu_block_index()\ndeclare i32 @"__tslang_gpu_block_index|1"()\n'
                       'declare i32 @"__tslang_gpu_block_index|2"()\n')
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
