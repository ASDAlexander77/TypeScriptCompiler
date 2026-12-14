// npuResize's modes are nearest, linear and cubic
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (m) => npuResize(m, 2, { mode: "area" }), [x, 2, 3]);
}
