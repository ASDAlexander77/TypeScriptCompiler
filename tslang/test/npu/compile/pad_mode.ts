// npuPad's modes are constant, edge, reflect and symmetric
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (m) => npuPad(m, 1, { mode: "wrap" }), [x, 2, 3]);
}
