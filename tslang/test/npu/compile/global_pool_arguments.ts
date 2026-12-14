// npuGlobalAvgPool takes the input alone
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (v) => npuGlobalAvgPool(v, { kernel: 2 }), [x, 1, 2, 4, 4]);
}
