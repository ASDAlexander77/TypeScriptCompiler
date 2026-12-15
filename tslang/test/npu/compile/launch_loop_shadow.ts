// npuLaunch: a loop's local named as a local before the loop (on the CPU it would hide it)
@kernel
function hidden(i: int, x: f16[]) {
    let v = x[i];
    for (let k = 0; k < 2; k++) {
        const v = k;
        x[i] = x[i] + v;
    }
    x[i] = x[i] + v;
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(hidden, 3, x);
}
