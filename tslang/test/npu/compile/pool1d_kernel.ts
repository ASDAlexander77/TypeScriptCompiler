// npuMaxPool1d's options are numbers
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (v) => npuMaxPool1d(v, { kernel: [2, 2] }), [x, 1, 2, 16]);
}
