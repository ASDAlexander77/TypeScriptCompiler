// -mm=own (TSLANG 235): a `let` that borrows a `const`'s value is used after the const is moved away.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
let keepG: L | null = null;
function keep(n: L) { keepG = n; }

function main() {
    const a = new L(0);
    let q: L | null = a;
    keep(a);
    print(q!.i);
}
