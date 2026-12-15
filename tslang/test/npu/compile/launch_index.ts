// npuLaunch: the thread's index is no value on the NPU
@kernel
function ramp(i: int, out: f16[]) {
    out[i] = i * 2;
}

function main() {
    const out: f16[] = [0, 0, 0];
    npuLaunch(ramp, 3, out);
}
