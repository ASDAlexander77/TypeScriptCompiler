// npuLaunch: element-wise @kernels made NPU programs - a select of a number argument; locals in branches, nested ifs,
// an array written in place, && ! and a value used twice named once (s<k>, g<k>); op=; an array written in one branch
@kernel
function blend(i: int, a: f16[], b: f16[], out: f16[], scale: number) {
    out[i] = a[i] > 0 ? a[i] * scale + b[i] : b[i];
}

@kernel
function clamp(i: int, x: f16[], lo: f16[]) {
    let v = x[i] * 2;
    if (v < -1) {
        v = -1;
        lo[i] = 1;
    } else if (v > 1 && !(x[i] == 0.75)) {
        v = 1;
    }
    x[i] = v;
}

@kernel
function accumulate(i: int, acc: f16[], x: f16[], k: int) {
    acc[i] += x[i] * k;
}

function main() {
    const a: f16[] = [1, -2, 3];
    const b: f16[] = [4, 5, 6];
    const out: f16[] = [0, 0, 0];
    npuLaunch(blend, 3, a, b, out, 1.5);
    npuLaunch(clamp, 3, a, b);
    npuLaunch(accumulate, 3, out, a, 2);
}
