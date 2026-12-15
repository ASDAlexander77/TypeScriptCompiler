// npuLaunch: a function a kernel calls reading a name not its own (the kernel's parameter): its parameters only
let scale = 2;

function scaled(v: f16) {
    return v * scale;
}

@kernel
function twice(i: int, x: f16[]) {
    x[i] = scaled(x[i]);
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(twice, 3, x);
}
