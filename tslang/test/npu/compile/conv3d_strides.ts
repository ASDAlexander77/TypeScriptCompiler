// npuConv3d's options are a number or one for each of depth, height and width
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (v, f) => npuConv3d(v, f, { strides: [2, 2] }), [x, 1, 2, 4, 4, 4], [x, 2, 2, 3, 3, 3]);
}
