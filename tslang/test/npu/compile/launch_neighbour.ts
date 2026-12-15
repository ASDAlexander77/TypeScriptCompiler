// npuLaunch: a kernel reading x[2 * i] is not a shifted read (x[i + k]): another element than the NPU can give
@kernel
function every2(i: int, x: f16[], out: f16[]) {
    out[i] = x[2 * i];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const out: f16[] = [0, 0];
    npuLaunch(every2, 2, x, out);
}
