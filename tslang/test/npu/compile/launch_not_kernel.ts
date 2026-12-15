// npuLaunch takes a @kernel function
function twice(i: int, x: f16[]) {
    x[i] = x[i] * 2;
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(twice, 3, x);
}
