// an input is written as [array, its sizes]
function main() {
    const x: f16[] = [1, 2];
    const y: f16[] = [0, 0];
    npuRun(y, (x) => x + 1, x);
}
