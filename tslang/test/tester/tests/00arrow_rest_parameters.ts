// functions given as a type with a rest parameter: each parameter is an element of it (#1683)
type F = (...a: number[]) => number;
const top1: F = (a, b) => a + b;
const top2: F = (a: number, ...rest: number[]) => a * 100 + rest.length * 10 + (rest.length > 0 ? rest[0] : 0);
const fewer: (a: number, b: number) => number = (a: number) => -a;
class C { f: F = (a, b) => a + b; }
function use(f: F) { return f(1, 2.5, 3); }
function named(a: number, ...rest: number[]) { return a + rest.length; }
function main() {
    assert(top1(1, 2.5) == 3.5 && top2(1, 2, 3) == 122 && top2(5) == 500 && fewer(3, 4) == -3);
    const list: F[] = [(a, b) => a + b, (...n) => n.length, a => -a];
    assert(list[0](1, 2) == 3 && list[1](1, 2, 3) == 3 && list[2](4) == -4);
    assert(new C().f(1, 2) == 3 && use((a, ...r) => a + r.length) == 3 && use(named) == 3);
    let k = 10; const local: F = (a, ...r) => a + r.length + k; k = 20;
    assert(local(1, 2, 3) == 23 && use(local) == 23);
    const v: (a: number, ...r: number[]) => number = named; const w: F = v; assert(w(7, 1, 1) == 9);
    const s: (...a: string[]) => string = (a, ...r) => a + "!" + r[0] + "+" + r[1]; assert(s("x", "y" + k, "z") == "x!y20+z");
    print("done.");
}
main();
