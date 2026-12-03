// gpuFold combines values a GPU holds: a number, an integer, a float, a boolean, a tuple or object type of those
function main() {
    const names: string[] = ["a", "b"];
    const all = gpuFold((i: int) => names[i], 2, (p: string, q: string) => p + q);
}
