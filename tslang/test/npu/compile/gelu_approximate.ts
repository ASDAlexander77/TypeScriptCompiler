// npuGelu's approximate is "none" or "tanh"
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (m) => npuGelu(m, { approximate: "sigmoid" }), [x, 2, 3]);
}
