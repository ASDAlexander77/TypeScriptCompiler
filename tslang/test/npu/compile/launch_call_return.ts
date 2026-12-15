// npuLaunch: a function a kernel calls returning from inside an if: its one return is its last statement
function positive(v: f16) {
    if (v < 0) {
        return 0;
    }
    return v;
}

@kernel
function relu(i: int, x: f16[]) {
    x[i] = positive(x[i]);
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(relu, 3, x);
}
