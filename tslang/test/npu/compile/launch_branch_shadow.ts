// npuLaunch: an if's branch declaring a local named as one before it (on the CPU it would hide that one)
@kernel
function hidden(i: int, x: f16[], out: f16[]) {
    let v = x[i];
    if (v > 0) {
        const v = 2;
        out[i] = v;
    }
    out[i] = v;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(hidden, 3, x, out);
}
