// npuMatMul has no accumulate (gpuMatMul's): an error naming the options it has
function main() {
    const a: f16[] = [];
    const b: f16[] = [];
    const c: f16[] = [];
    npuMatMul(c, a, b, 2, 3, 4, { accumulate: true });
}
