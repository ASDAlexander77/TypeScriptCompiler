// npuTopK's k is written in the call
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    const k = 2;
    npuRun(y, (m) => npuTopK(m, k), [x, 2, 3]);
}
