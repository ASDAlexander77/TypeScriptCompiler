"""Checks gpumatmul.ll's kernels on an NVIDIA GPU, outside tslang (generate.py's gate): each entry point compiled to
PTX with a kernel that calls it and tslang's stubs defined as NVVM's ids, run through the CUDA driver (ctypes, no
SDK headers), C compared with the CPU.

  python check.py <llvm bin with NVPTX> <variant> <m> <n> <k>      e.g. f32_nn 65 63 129
  python check.py <llvm bin with NVPTX> all                        every variant at the sizes below
  python check.py <llvm bin with NVPTX> time <variant> <n> <reps>  TFLOPS of n x n x n

A variant without `_acc` is given C full of 12345 (it must not read C); one with `_acc` C full of known values, which
the product is added to. Every element is compared when m·n·k is small, else rows and columns at the edges and a
sample. TSLANG_NVPTX_LLC names an llc to use instead of the bin's. Relative tolerance: f32 1e-5·k, f64 1e-12·k (summation order and fused multiply-add). Exit code 0 when all pass.
"""
import ctypes
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
# (m, n, k[, shift]): shift > 0 places the matrices that many elements past an aligned address (the full tiles' path
# for rows that are not 16-byte aligned); 128 x 128 x 36 and x 37 take the aligned path and not, by k
SIZES = [(1, 1, 1), (7, 5, 3), (64, 64, 64), (65, 63, 129), (300, 96, 37), (128, 128, 36), (128, 128, 37),
         (128, 128, 64, 1), (1, 70, 5), (70, 3, 9), (66, 66, 0), (1024, 1024, 1024)]
VARIANTS = ["%s_%s%s" % (t, f, a) for t in ("f32", "f64") for f in ("nn", "nt", "tn") for a in ("", "_acc")]

STUBS = """
define i32 @__tslang_gpu_thread_index() { %r = call i32 @llvm.nvvm.read.ptx.sreg.tid.x() ret i32 %r }
define i32 @"__tslang_gpu_thread_index|1"() { %r = call i32 @llvm.nvvm.read.ptx.sreg.tid.y() ret i32 %r }
define i32 @__tslang_gpu_block_index() { %r = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() ret i32 %r }
define i32 @"__tslang_gpu_block_index|1"() { %r = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() ret i32 %r }
define i32 @"__tslang_gpu_block_index|2"() { %r = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z() ret i32 %r }
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
"""


def build_ptx(bin_dir, variants):
    tool = lambda name: os.path.join(bin_dir, name + ".exe" if os.name == "nt" else name)
    work = tempfile.mkdtemp(prefix="gpumm-check-")
    test = os.path.join(work, "test.ll")
    with open(test, "w") as f:
        f.write('target triple = "nvptx64-nvidia-cuda"\n' + STUBS)
        for v in variants:
            f.write("declare void @tslang_gpumm_%s(ptr, ptr, ptr, i32, i32, i32)\n" % v)
            f.write("define ptx_kernel void @k_%s(ptr %%c, ptr %%a, ptr %%b, i32 %%m, i32 %%n, i32 %%k) {\n"
                    "  call void @tslang_gpumm_%s(ptr %%c, ptr %%a, ptr %%b, i32 %%m, i32 %%n, i32 %%k)\n"
                    "  ret void\n}\n" % (v, v))
    linked = os.path.join(work, "linked.ll")
    subprocess.run([tool("llvm-link"), "-S", test, os.path.join(HERE, "gpumatmul.ll"), "-o", linked], check=True)
    # PTX names have no `|` or `.` (tslang's own device module gets the same)
    text = open(linked).read()
    text = re.sub(r'@"([^"]+)"', lambda m: "@" + re.sub(r"[^A-Za-z0-9_]", "_", m.group(1)), text)
    with open(linked, "w") as f:
        f.write(text)
    opt = os.path.join(work, "opt.bc")
    subprocess.run([tool("opt"), "-O3", "-mcpu=sm_120", linked, "-o", opt], check=True)
    ptx = os.path.join(work, "gpumm.ptx")
    llc = os.environ.get("TSLANG_NVPTX_LLC") or tool("llc")
    subprocess.run([llc, "-O3", "-mcpu=sm_120", opt, "-o", ptx], check=True)
    return ptx


cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so")


def ck(r, what):
    if r != 0:
        raise SystemExit("%s failed: CUDA error %d" % (what, r))


def init(ptx):
    ck(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    ck(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    ck(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    ck(cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    mod = ctypes.c_void_p()
    ck(cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(open(ptx, "rb").read() + b"\0")), "cuModuleLoadData")
    return mod


def device(host, shift=0):
    """host's elements on the GPU, `shift` elements past the allocation's (aligned) start; returns their address"""
    d = ctypes.c_uint64()
    size = max(len(host) * host.itemsize, 8)
    ck(cuda.cuMemAlloc_v2(ctypes.byref(d), ctypes.c_size_t(size + shift * host.itemsize)), "cuMemAlloc")
    allocations[d.value + shift * host.itemsize] = d.value
    d = ctypes.c_uint64(d.value + shift * host.itemsize)
    if len(host):
        ck(cuda.cuMemcpyHtoD_v2(d, ctypes.c_void_p(host.buffer_info()[0]), ctypes.c_size_t(size)), "cuMemcpyHtoD")
    return d


allocations = {}


def free(d):
    cuda.cuMemFree_v2(ctypes.c_uint64(allocations.pop(d.value)))


def launcher(mod, variant, c, a, b, m, n, k):
    fn = ctypes.c_void_p()
    ck(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, ("k_" + variant).encode()), "cuModuleGetFunction")
    values = [ctypes.c_uint64(c.value), ctypes.c_uint64(a.value), ctypes.c_uint64(b.value),
              ctypes.c_int32(m), ctypes.c_int32(n), ctypes.c_int32(k)]
    params = (ctypes.c_void_p * 6)(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values])
    tm = (m + 63) // 64
    gx, gy, gz = (n + 63) // 64, min(tm, 65535), (tm + 65534) // 65535

    def launch():
        if gx and gy:
            ck(cuda.cuLaunchKernel(fn, gx, gy, gz, 8, 8, 1, 0, None, params, None), "cuLaunchKernel")
    launch.keep = (values, params)
    return launch


def operands(variant, m, n, k):
    code = "f" if variant.startswith("f32") else "d"
    form = variant[4:6]
    a = array(code, (((i * 7) % 13) / 13.0 - 0.5 for i in range(m * k)))
    b = array(code, (((i * 5) % 11) / 11.0 - 0.5 for i in range(k * n)))
    acc = variant.endswith("_acc")
    c0 = array(code, (((i * 3) % 7) / 7.0 if acc else 12345.0 for i in range(m * n)))
    at = (lambda i, p: a[i * k + p]) if form != "tn" else (lambda i, p: a[p * m + i])
    bt = (lambda p, j: b[p * n + j]) if form != "nt" else (lambda p, j: b[j * k + p])
    return code, a, b, c0, at, bt, acc


def check(mod, variant, m, n, k, shift=0):
    code, a, b, c0, at, bt, acc = operands(variant, m, n, k)
    dc, da, db = device(c0, shift), device(a, shift), device(b, shift)
    launcher(mod, variant, dc, da, db, m, n, k)()
    ck(cuda.cuCtxSynchronize(), "launch %s %dx%dx%d" % (variant, m, n, k))
    c = array(code, bytes(m * n * c0.itemsize))
    if m * n:
        ck(cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(c.buffer_info()[0]), dc, ctypes.c_size_t(m * n * c0.itemsize)),
           "cuMemcpyDtoH")
    for d in (dc, da, db):
        free(d)
    if m * n * k <= 3_000_000:
        places = [(i, j) for i in range(m) for j in range(n)]
    else:
        rnd = random.Random(1)
        places = [(i, j) for i in (0, m - 1, m // 2) for j in range(n)]
        places += [(i, j) for j in (0, n - 1) for i in range(m)]
        places += [(rnd.randrange(m), rnd.randrange(n)) for _ in range(500)]
    tol = (1e-5 if code == "f" else 1e-12) * max(k, 1)
    worst = 0.0
    for i, j in places:
        want = (c0[i * n + j] if acc else 0.0) + sum(at(i, p) * bt(p, j) for p in range(k))
        scale = max(1.0, (abs(c0[i * n + j]) if acc else 0.0) + sum(abs(at(i, p) * bt(p, j)) for p in range(k)))
        err = abs(c[i * n + j] - want) / scale
        worst = max(worst, err)
        if err > tol or c[i * n + j] != c[i * n + j]:
            print("FAIL %s %dx%dx%d%s: c[%d,%d] = %r, want %r" % (variant, m, n, k, " +%d" % shift if shift else "", i, j, c[i * n + j], want))
            return False
    print("ok   %s %dx%dx%d%s (worst %.1e, %d elements)" % (variant, m, n, k, " +%d" % shift if shift else "", worst, len(places)))
    return True


def timing(mod, variant, n, reps):
    code, a, b, c0, *_ = operands(variant, n, n, n)
    dc, da, db = device(c0), device(a), device(b)
    launch = launcher(mod, variant, dc, da, db, n, n, n)
    start, stop = ctypes.c_void_p(), ctypes.c_void_p()
    ck(cuda.cuEventCreate(ctypes.byref(start), 0), "cuEventCreate")
    ck(cuda.cuEventCreate(ctypes.byref(stop), 0), "cuEventCreate")
    for _ in range(3):
        launch()
    ck(cuda.cuCtxSynchronize(), "warmup")
    ck(cuda.cuEventRecord(start, None), "cuEventRecord")
    for _ in range(reps):
        launch()
    ck(cuda.cuEventRecord(stop, None), "cuEventRecord")
    ck(cuda.cuEventSynchronize(stop), "cuEventSynchronize")
    ms = ctypes.c_float()
    ck(cuda.cuEventElapsedTime(ctypes.byref(ms), start, stop), "cuEventElapsedTime")
    per = ms.value / reps
    print("%s n=%d: %.3f ms, %.2f TFLOPS" % (variant, n, per, 2.0 * n ** 3 / (per / 1000.0) / 1e12))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    bin_dir, what = sys.argv[1], sys.argv[2]
    if what == "time":
        mod = init(build_ptx(bin_dir, [sys.argv[3]]))
        timing(mod, sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        return
    if what == "all":
        mod = init(build_ptx(bin_dir, VARIANTS))
        results = [check(mod, v, *s) for v in VARIANTS for s in SIZES]
    else:
        mod = init(build_ptx(bin_dir, [what]))
        results = [check(mod, what, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))]
    print("%d of %d passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
