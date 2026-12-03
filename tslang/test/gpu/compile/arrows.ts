// Arrow functions as kernels: captures of every kind (a number, an int, a float, a boolean, arrays, class
// objects), a grid, gpuReduce/gpuMin of an arrow, one with an argument of its own, an expression body
class Body {
    x: number = 0;
    v: number = 1;
}

function main() {
    const n = 64;
    const a: number[] = [];
    const ints: int[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i);
        ints.push(0);
    }
    const scale = 2.5;
    const offset: int = 3;
    const half: float = 0.5;
    const on = true;
    const bodies: Body[] = [new Body(), new Body()];
    gpuLaunch((i: int) => {
        a[i] = on ? a[i] * scale + half : 0;
    }, n);
    gpuLaunch((i) => ints[i] = i + offset, n);
    gpuLaunch((x: int, y: int) => {
        a[y * 8 + x] = x * y;
    }, [8, 8]);
    gpuLaunch((i: int, extra: number[]) => {
        bodies[i].x = bodies[i].v + extra[i];
    }, 2, [1, 2]);
    print(gpuReduce((i: int) => a[i] * scale, n), gpuMin((i: int) => a[i], n));
}
