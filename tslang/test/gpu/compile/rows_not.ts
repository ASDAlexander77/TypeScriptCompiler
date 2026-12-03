// launches with something between them that the CPU reads or writes, or calls: each copies its arrays as
// before, with no __tslang_gpu_launches_begin
@kernel
function scale(i: int, a: number[]) {
    a[i] = a[i] * 2;
}

function count(a: number[]): int {
    return a.length;
}

// an element read between the launches
function readBetween(a: number[]) {
    for (let r = 0; r < 4; r++) {
        gpuLaunch(scale, a.length, a);
        if (a[0] > 100) break;
    }
}

// the loop's condition reads an element
function untilLarge(a: number[]) {
    while (a[0] < 1000) gpuLaunch(scale, a.length, a);
}

// a call between them
function called(a: number[]) {
    gpuLaunch(scale, count(a), a);
    gpuLaunch(scale, count(a), a);
}

// a print between them
function printed(a: number[]) {
    gpuLaunch(scale, a.length, a);
    print("between");
    gpuLaunch(scale, a.length, a);
}

// a write of an element between them
function written(a: number[]) {
    gpuLaunch(scale, a.length, a);
    a[1] = 5;
    gpuLaunch(scale, a.length, a);
}

// one launch alone
function single(a: number[]) {
    gpuLaunch(scale, a.length, a);
}

function main() {
    const a: number[] = [1, 2, 3];
    readBetween(a);
    untilLarge(a);
    called(a);
    printed(a);
    written(a);
    single(a);
    print(a[0]);
}
