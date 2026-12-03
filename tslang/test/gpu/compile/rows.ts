// gpuLaunch calls with nothing between them that reads or writes the program's memory keep their arrays on the GPU
// from the first to the last (tslang/gpu.cpp's keepLaunchRowsOnGpu): each of these is bracketed by
// __tslang_gpu_launches_begin and _end
@kernel
function step(i: int, a: number[], b: number[]) {
    b[i] = a[i] * 0.5 + 1;
}

@kernel
function scale(i: int, a: number[]) {
    a[i] = a[i] * 2;
}

// a loop of launches, swapping the arrays, its count an array's length
function swapping(a: number[], b: number[]) {
    for (let r = 0; r < 10; r++) {
        gpuLaunch(step, a.length, a, b);
        const t = a;
        a = b;
        b = t;
    }
}

// launches one after another
function inRow(a: number[], b: number[]) {
    gpuLaunch(step, a.length, a, b);
    gpuLaunch(scale, b.length, b);
    gpuLaunch(step, b.length, b, a);
}

// the loop's launches are a row; the read after it is not in it
function thenRead(a: number[]): number {
    let r = 0;
    while (r < 5) {
        gpuLaunch(scale, a.length, a);
        r++;
    }
    return a[0];
}

// in a catch and a finally (on Windows a funclet's calls carry its token, the row's too)
function caught(a: number[]) {
    try {
        throw 1;
    } catch (e) {
        gpuLaunch(scale, a.length, a);
        gpuLaunch(scale, a.length, a);
    } finally {
        gpuLaunch(scale, a.length, a);
        gpuLaunch(scale, a.length, a);
    }
}

function main() {
    const a: number[] = [1, 2, 3];
    const b: number[] = [0, 0, 0];
    swapping(a, b);
    inRow(a, b);
    print(thenRead(a));
    caught(a);
}
