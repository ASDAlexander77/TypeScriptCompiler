// gpuFilter's function says which elements to keep: it returns a boolean
function main() {
    const a: number[] = [5, 3, 9];
    const b = gpuFilter(a, (x) => x * 2);
}
