// gpuMap's results are made as objects of the class its function returns: one a class extends would lose a subclass
// object's own fields
class P { constructor(public x: number) {} }
class Q extends P { constructor(x: number, public y: number) { super(x); } }
function main() {
    const xs: number[] = [1, 2, 3];
    const ps = gpuMap(xs, (x: number): P => new Q(x, x));
}
