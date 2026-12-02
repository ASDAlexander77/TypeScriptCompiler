// a field of a tuple element past the end
@kernel
function k(i: int, ps: { x: number, y: number }[]) {
    ps[i + 1].y = i;
}

function main() {
    const ps: { x: number, y: number }[] = [{ x: 0, y: 0 }, { x: 0, y: 0 }];
    print("before");
    gpuLaunch(k, 2, ps);
    print("after");
}
