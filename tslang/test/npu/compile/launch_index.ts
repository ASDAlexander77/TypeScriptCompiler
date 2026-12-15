// npuLaunch: the thread's index as a value, made of it and numbers on the CPU: i * 2 + w and whether i % w is 0, and
// an element at an index made so
@kernel
function ramp(i: int, x: f16[], out: f16[], w: int) {
    const even = i % w == 0;
    out[i] = even ? i * 2 + w : x[i * i];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(ramp, 3, x, out, 2);
}
