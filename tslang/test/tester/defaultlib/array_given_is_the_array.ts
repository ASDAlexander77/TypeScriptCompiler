// an array of integers sorted by a function of numbers, given as `number[]` or taken apart is that array (#2802, #2803)
// (each program as Node runs it: the .expected is its output)

function f2_p_a1() {
    const xs = [3, 1, 2]; xs.sort((a: number, b: number) => a - b); print(xs.join());
}
f2_p_a1();

function f2_p_a2() {
    const xs: int[] = [3, 1, 2]; function cmp(a: number, b: number) { return a - b; } xs.sort(cmp); print(xs.join());
}
f2_p_a2();

function f2_p_a3() {
    const o = { k: [3, 1, 2] }; o.k.sort((a: number, b: number) => a - b); print(o.k.join());
}
f2_p_a3();

function f2_p_a4() {
    const m = new Map([["a", [3, 1, 2]]]); m.get("a")!.sort((a: number, b: number) => a - b); print(m.get("a")!.join());
}
f2_p_a4();

function f2_p_a5() {
    let xs = [3, 1, 2].map(x => x * 2); xs.sort((a: number, b: number) => a - b); print(xs.join()); const w = "ccc a bb".split(" ").map(s => s.length); w.sort((a: number, b: number) => a - b); print(w.join());
}
f2_p_a5();

function f2_p_a6() {
    const w = "abc".split("").map((s, i) => 3 - i); w.sort((a: number, b: number) => a - b); print(w.join()); const c = [..."bca"].map(s => s.charCodeAt(0)); c.sort((a: number, b: number) => a - b); print(c.join());
}
f2_p_a6();

function f2_p_a7() {
    function cmp(a: number, b: number) { return b - a; } const w = "ccc a bb".split(" ").map(s => s.length).sort(cmp); print(w.join());
}
f2_p_a7();

function f2_p_a8() {
    const keys = Object.keys({ a: 1, b: 2 }).map((k, i) => i); keys.sort((a: number, b: number) => b - a); print(keys.join());
}
f2_p_a8();

function f2_p_b1() {
    const v = [1, 2, 3]; let r: number[] = []; let a = 0; [a, ...r] = v; print(a, r.length, r[0]);
}
f2_p_b1();

function f2_p_b2() {
    const v = [1, 2, 3]; let r; [, ...r] = v; print(r.join());
}
f2_p_b2();

function f2_p_b3() {
    const v = [1, 2, 3]; let r; r = v.slice(1); print(r.length);
}
f2_p_b3();

function f2_p_b4() {
    const v = [1, 2, 3]; let r: any; [, ...r] = v; print(r.length, r[0], Array.isArray(r));
}
f2_p_b4();

function w_p_a1() {
    const xs = [3, 1, 2]; function add(v: number[]) { v.push(9); v[0] = 7; } add(xs); print(xs.join());
}
w_p_a1();

function w_p_a2() {
    const xs = [3, 1, 2]; const ys: number[] = xs; ys.push(9); print(xs.join());
}
w_p_a2();

function w_p_a3() {
    function bubble<T>(v: T[], less: (a: T, b: T) => boolean) { for (let i = 0; i < v.length; i++) for (let j = 0; j + 1 < v.length; j++) if (less(v[j + 1], v[j])) { const t = v[j]; v[j] = v[j + 1]; v[j + 1] = t; } } const xs = [3, 1, 2]; bubble(xs, (a: number, b: number) => a < b); print(xs.join()); const zs = [3, 1, 2]; bubble(zs, (a, b) => a < b); print(zs.join());
}
w_p_a3();

function w_p_a4() {
    const o = { k: [3, 1, 2] }; interface I { k: number[] } function f(i: I) { i.k.push(5); } f(o); print(o.k.join());
}
w_p_a4();

function w_p_a5() {
    class S { items: number[]; constructor(v: number[]) { this.items = v; } } const xs = [1, 2]; const s = new S(xs); s.items.push(3); print(xs.length);
}
w_p_a5();

function w_p_a6() {
    const g = [[1, 2], [3, 4]]; function z(m: number[][]) { m[0][0] = 9; m.push([0]); } z(g); print(g.length, g[0][0]);
}
w_p_a6();

function w_p_a7() {
    const xs = [3, 1, 2]; const m: Record<string, number[]> = { a: xs }; m.a.push(1); print(xs.length);
}
w_p_a7();

function w_p_a8() {
    const xs = [3, 1, 2]; xs.forEach((v: number, i: number, all: number[]) => { all[i] = v * 2; }); print(xs.join());
}
w_p_a8();

function w_p_b2() {
    function maxBy<T>(v: T[], f: (x: T) => number): T { let b = v[0]; for (const x of v) if (f(x) > f(b)) b = x; return b; } print(maxBy([3, 7, 2], (x: number) => x / 2)); function mapT<T>(v: T[], f: (x: T) => T): T[] { return v.map(f); } print(mapT([1, 2], (x: number) => x / 4).join()); const w = ["ccc", "a"].map(s => s.length); print(maxBy(w, (x: number) => -x));
}
w_p_b2();

function w_p_b3() {
    const m = new Map<string, number[]>(); const xs = [3, 1, 2]; m.set("a", xs); m.get("a")!.push(4); print(xs.length); const by = (d: number) => (a: number, b: number) => (a - b) * d; const ys = [2, 3, 1]; ys.sort(by(-1)); print(ys.join()); ys.sort(by(1)).push(7); print(ys.join()); const zs = [[2, 1], [0, 5]]; zs.sort((p: number[], q: number[]) => p[0] - q[0]); print(zs.join("|"));
}
w_p_b3();

function y_p_a1() {
    type F = (a: int, b: int) => number; function run(f: F) { return f(3, 4); } print(run((a: number, b: number) => a - b)); const k = 10; print(run((a: number, b: number) => a * k + b)); function cmp(a: number, b: number) { return a / b; } print(run(cmp));
}
y_p_a1();

function y_p_a2() {
    type G = (a: index) => boolean; function run(f: G) { return f(3); } print(run((a: number) => a > 2.5));
}
y_p_a2();

function y_p_a3() {
    const xs: int[] = [3, 1]; const f: (a: int, b: int) => number = (a: number, b: number) => a - b; xs.sort(f); print(xs.join());
}
y_p_a3();

function y_p_a4() {
    const xs = [3, 1]; xs.sort<int>((a: number, b: number) => a - b); print(xs.join());
}
y_p_a4();

print("done.");
