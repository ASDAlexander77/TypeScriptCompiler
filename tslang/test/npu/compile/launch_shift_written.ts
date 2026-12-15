// npuLaunch: a kernel reading x[i - 1] of an array it writes: in parallel each element would read another's old or
// new value
@kernel
function prefix(i: int, x: f16[]) {
    x[i] = x[i] + x[i - 1];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    npuLaunch(prefix, 4, x);
}
