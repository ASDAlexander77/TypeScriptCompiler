// one object of an object type given to a kernel: an error naming the named tuple to give (an array of an object type
// is taken, each object's fields copied in and back: object_type_kernel.ts)
@kernel
function k(i: int, p: { x: number, y: number }) {
    print(p.x);
}

function main() {
    const p: { x: number, y: number } = { x: 0, y: 0 };
    gpuLaunch(k, 1, p);
}
