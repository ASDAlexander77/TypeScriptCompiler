// -mm=own: gpuMap to objects is an error (each object would need an owner the GPU cannot give it)
function main() {
    const xs: number[] = [];
    for (let i = 0; i < 64; i++) xs.push(i);
    const points = gpuMap(xs, (x: number, i: int) => ({ x: x, y: x * 2 }));
    print(points.length);
}
