// -mm=own: tuple literals nested in tuple literals that hold class objects (`[x, [new C(x), [x, x]]]`, a `let`'s
// object moved in, a returned one); looped
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 300; k++) this.a.push(k); } }
function fresh(x: number): number {
    const nt: [number, [C, number[]]] = [x, [new C(x), [x, x]]];
    nt[1][1].push(5);
    return nt[1][0].x + nt[1][1].length;
}
function movedLet(x: number): number {
    let c = new C(x);
    const nt: [number, [C, number]] = [x, [c, 1]];
    return nt[1][0].x;
}
function deeper(x: number): number {
    const nt: [number, [number, [C, C]]] = [x, [x, [new C(x), new C(x + 1)]]];
    return nt[1][1][0].x + nt[1][1][1].x;
}
function returned(x: number): [number, [C, number[]]] {
    return [x, [new C(x), [x]]];
}
function reassigned(x: number): number {
    let nt: [number, [C, number]] = [x, [new C(x), 1]];
    nt = [x + 1, [new C(x + 2), 2]];
    return nt[1][0].x;
}
function main() {
    let s = 0;
    for (let i = 0; i < 10000; i++) {
        s += fresh(i) + movedLet(i) + deeper(i) + returned(i)[1][0].x + reassigned(i);
    }
    print(s);
}
