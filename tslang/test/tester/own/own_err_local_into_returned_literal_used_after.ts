// The literal that is returned took the local's value (#2871)
type T = { v: number; l: T | null };
function mk(n: number): T { return { v: n, l: null }; }
function f(): T {
    let l = mk(4);
    const m: T = { v: 1, l };
    print(l.v);
    return m;
}
function main() { print(f().v); }
