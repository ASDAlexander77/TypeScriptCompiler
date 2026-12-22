// A tuple is a value, so one held twice is held as two: a write to an element of one is not seen through the other. Each
// of these was lost with no message (#2395); USER RULING 2026-12-22: a compile error.
type T = [number, string];
class Keeper { constructor(public f: T) {} }

function alias() { const v: T = [1, "t"]; const r = v;
    r[0] = 2; return v[0]; }
function increment() { const v: T = [1, "t"]; let r = v;
    r[0]++; return v[0]; }
function write(t: T) {
    t[0] = 2; }
function parameter() { const v: T = [1, "t"]; write(v); return v[0]; }
function field() { const v: T = [1, "t"]; const k = new Keeper(v);
    k.f[0] = 2; return v[0]; }
function each(f: (t: T) => void) { const a: T[] = [[1, "t"]]; f(a[0]); return a[0][0]; }
function callback() { return each(t => {
    t[0] = 2; }); }
function named() { const v: [x: number, y: string] = [1, "t"]; const r = v;
    r[0] = 2; return v[0]; }
function older() { const v: T = [1, "t"]; let old = v;
    v[0] = 2; return old[0]; }
// (a const given a tuple nobody else had is no variable, but the tuple itself)
function made(): T { return [1, "t"]; }
function element() { const v = made(); const a: T[] = [v];
    a[0][0] = 2; return v[0]; }
function twice() { const v = made(); const a: T[] = [v, v];
    a[0][0] = 2; return a[1][0]; }
function pushedAgain() { const v = made(); const a: T[] = []; for (let i = 0; i < 2; i++) a.push(v);
    a[0][0] = 2; return a[1][0]; }
function captured() { const v = made(); const f = () => { const r = v;
    r[0] = 2; }; f(); return v[0]; }
function inObject() { const v = made(); const ks: Keeper[] = [new Keeper([1, "k"])]; ks[0].f = v;
    ks[0].f[0] = 2; return v[0]; }

function main() {
    print(alias(), increment(), parameter(), field(), callback(), named(), older());
    print(element(), twice(), pushedAgain(), captured(), inObject());
}
