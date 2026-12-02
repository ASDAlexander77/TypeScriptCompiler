// a field of an object element read past the end
@kernel
function k(i: int, ps: { x: number, y: number }[], out: number[]) {
    out[i] = ps[i + 2].x;
}

function main() {
    const ps: { x: number, y: number }[] = [{ x: 1, y: 0 }, { x: 2, y: 0 }, { x: 3, y: 0 }];
    const out: number[] = [0, 0, 0];
    print("before");
    gpuLaunch(k, 3, ps, out);
    print("after");
}
