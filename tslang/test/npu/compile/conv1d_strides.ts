// npuConv1d's options are numbers
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (v, f) => npuConv1d(v, f, { strides: [2, 2] }), [x, 1, 2, 16], [x, 2, 2, 3]);
}
