// -mm=own: a `let` object moved into a tuple nested two levels deep (`[x, [x, [c, 1]]]`), written through after it
// while the tuple holds it (spec 29), the tuple returned or read; looped.
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 300; k++) this.a.push(k); } }
function f(x: number): [number, [number, [C, number]]] {
    let c = new C(x);
    const nt: [number, [number, [C, number]]] = [x, [x, [c, 1]]];
    c.x = 9;
    return nt;
}
function g(x: number): number {
    let c = new C(x);
    const nt: [number, [number, [C, number]]] = [x, [x, [c, 1]]];
    c.x = 9;
    return nt[1][1][0].x + c.x;
}
function main() { let s: number = 0; for (let i = 0; i < 10000; i++) s += f(i)[1][1][0].x + g(i); print(s); }
