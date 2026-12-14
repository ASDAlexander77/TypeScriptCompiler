// npuAvgPool3d's kernel is a number or one for each of depth, height and width
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (v) => npuAvgPool3d(v, { kernel: [2, 2] }), [x, 1, 2, 4, 4, 4]);
}
