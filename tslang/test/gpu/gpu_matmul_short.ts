// gpuMatMul's length checks count in numbers, not 32-bit integers: m = k = 65536 is 4294967296 elements of a, which
// a 32-bit product would wrap to 0 (and pass). Stops the program before anything is launched, with the RangeError
//
//   gpuMatMul: a has 10 elements, m x k is 4294967296
//
//   tslang --emit=jit gpu_matmul_short.ts
function main() {
    const a: float[] = [];
    const b: float[] = [];
    const c: float[] = [];
    a.length = 10;
    gpuMatMul(c, a, b, 65536, 1, 65536);
}
