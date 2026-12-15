// npuLaunch: a function a kernel calls given an array, reading its elements: values only
function first(a: f16[]) {
    return a[0];
}

@kernel
function copy(i: int, x: f16[]) {
    x[i] = first(x);
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(copy, 3, x);
}
