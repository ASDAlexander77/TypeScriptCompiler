// the default library's declaration of Math.random: the test compiles with --no-default-lib
declare namespace Math {
    function random(): number;
}

@kernel
function k(i: int, x: number[], y: number[]) {
    y[i] = x[i] * Math.random();
}

function main() {
    const x: number[] = [1.5, -2.5];
    const y: number[] = [0, 0];
    gpuLaunch(k, 2, x, y);
}
