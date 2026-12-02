// a call of a @gpu function is a launch: fill(4, a) is gpuLaunch(fill, 4, a), and, called before the function is
// defined, it is still one; on a grid, place([2, 2], ...) has the 2D entry
function main() {
    const a: number[] = [0, 0, 0, 0];
    fill(4, a);
    place([2, 2], a);
}

@gpu
function fill(i: int, a: number[]) {
    a[i] = i;
}

@gpu
function place(x: int, y: int, a: number[]) {
    a[y * 2 + x] = x + 10 * y;
}
