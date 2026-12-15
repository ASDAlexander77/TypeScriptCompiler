// npuLaunch: 64 passes of a long body make a graph larger than the NPU's (500 values and operations)
@kernel
function long(i: int, x: f16[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < 64; k++) {
        s = s * 0.5 + x[i] * k - x[i] / (k + 1) + 1;
    }
    out[i] = s;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(long, 3, x, out);
}
