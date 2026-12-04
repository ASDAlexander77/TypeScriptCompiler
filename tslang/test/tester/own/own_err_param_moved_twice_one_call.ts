class N { x: number; constructor(x: number) { this.x = x; } }
// f keeps both parameters (it assigns them): `f(p, p)` gives p away twice (found by mm_fuzz.py --deep)
function f(a: N, b: N): number { a = new N(5); b = new N(6); return a.x + b.x; }
function g(p: N): number {
    return f(p, p);
}
function main() {
    print(g(new N(8)));
}
