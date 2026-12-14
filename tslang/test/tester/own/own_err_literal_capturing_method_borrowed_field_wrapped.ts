// #1362: the same with the capturing literal wrapped in another literal
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
function st(c: S, d: S) { const o = { f: () => c.x }; const w = { o: o, a: d.v }; w.o.f(); return w.a; }
function main() {
    let total = 0;
    for (let i = 0; i < 10; i++) {
        const d = new S(i); total += st(new S(i), d)[0];
    }
    print(total);
}
