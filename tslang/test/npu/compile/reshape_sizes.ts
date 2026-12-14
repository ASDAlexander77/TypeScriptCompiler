// a reshape's sizes are written in the call
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    const sizes = [3, 2];
    npuRun(y, (m) => npuReshape(m, sizes), [x, 2, 3]);
}
