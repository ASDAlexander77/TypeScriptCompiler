// npuLaunch: a function a kernel calls calling itself: not inlined
function down(v: f16): f16 {
    return v > 0 ? down(v - 1) : v;
}

@kernel
function ground(i: int, x: f16[]) {
    x[i] = down(x[i]);
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(ground, 3, x);
}
