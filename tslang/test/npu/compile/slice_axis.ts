// a slice's axis, start and end are written in the call
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    const start = 1;
    npuRun(y, (m) => npuSlice(m, 0, start), [x, 2, 3]);
}
