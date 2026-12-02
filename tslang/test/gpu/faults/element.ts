// a whole tuple element past the end
@kernel
function k(i: int, ps: [number, int][]) {
    ps[i + 3] = [i, i];
}

function main() {
    const ps: [number, int][] = [[0, 0], [0, 0], [0, 0]];
    print("before");
    gpuLaunch(k, 3, ps);
    print("after");
}
