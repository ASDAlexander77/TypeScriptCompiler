// npuRun's arrow reads its parameters only: a variable of the program is an input to give
function main() {
    const x: f16[] = [1, 2];
    const y: f16[] = [0, 0];
    const s = 2;
    npuRun(y, (x) => x * s, [x, 2]);
}
