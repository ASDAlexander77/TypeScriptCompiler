// npuRun: comparisons, && || ! and ? : - a select, and a condition left as the result (1 or 0)
function main() {
    const x: f16[] = [1, -2, 3, 0];
    const y: f16[] = [0, 0, 0, 0];
    npuRun(y, (p) => (p > 0 && !(p == 3) ? p * 2 : -p), [x, 4]);
    npuRun(y, (p) => p <= 1 || p >= 2, [x, 4]);
}
