// -mm=own: gpuMap to objects of an object type - the copy back makes each object of what the kernel wrote into its
// empty slot, and the new array owns it
function main() {
    const xs: number[] = [];
    for (let i = 0; i < 64; i++) xs.push(i);
    const points = gpuMap(xs, (x: number, i: int) => ({ x: x, y: x * 2 }));
    print(points.length);
}
