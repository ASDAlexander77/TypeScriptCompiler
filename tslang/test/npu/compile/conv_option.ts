// npuConv2d's options are strides, pads, dilations and groups
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (x, f) => npuConv2d(x, f, { padding: 1 }), [x, 1, 2, 4, 4], [x, 2, 1, 3, 3]);
}
