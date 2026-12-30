// a call of an @npu function is a launch on the NPU: scale(3, x, out, 1.5) is npuLaunch(scale, 3, x, out, 1.5), and,
// called before the function is defined, it is still one. Three calls one after another are one group
function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    const half: f16[] = [0, 0, 0];
    scale(3, x, out, 1.5);
    copy(out.length, out, half);
    npuLaunch(scale, 3, half, x, 2);
}

@npu
function scale(i: int, x: f16[], out: f16[], k: number) {
    out[i] = x[i] * k;
}

@npu
function copy(i: int, x: f16[], out: f16[]) {
    out[i] = x[i];
}
