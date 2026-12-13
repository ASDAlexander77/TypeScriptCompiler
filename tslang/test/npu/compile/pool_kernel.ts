// a pooling's kernel is given
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (x) => npuMaxPool(x, { strides: 2 }), [x, 1, 2, 4, 4]);
}
