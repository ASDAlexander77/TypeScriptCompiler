// npuRun's arrays are f16[]
function main() {
    const x: number[] = [1, 2];
    const y: f16[] = [0, 0];
    npuRun(y, (x) => x + 1, [x, 2]);
}
