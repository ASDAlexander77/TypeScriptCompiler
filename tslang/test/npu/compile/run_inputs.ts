// npuRun's arrow takes a parameter per input
function main() {
    const x: f16[] = [1, 2];
    const y: f16[] = [0, 0];
    npuRun(y, (x, z) => x + z, [x, 2]);
}
