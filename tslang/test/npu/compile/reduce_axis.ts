// a reduction's axis is written in the call
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    const axis = 0;
    npuRun(y, (m) => npuSum(m, axis), [x, 2, 3]);
}
