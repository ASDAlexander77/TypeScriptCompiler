// npuRun's results: a list of arrays and a list of as many expressions
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun([y, y], (a) => [npuSum(a)], [x, 2, 3]);
}
