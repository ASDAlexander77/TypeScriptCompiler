// gpuFold's kernel returns objects whose fields the GPU copies: not a string's
class Named { constructor(public x: number, public name: string) {} }
function main() {
    const xs: number[] = [1, 2, 3];
    const fold = gpuFold((i: int) => new Named(xs[i], "a"), xs.length, (a: Named, b: Named) => a);
}
