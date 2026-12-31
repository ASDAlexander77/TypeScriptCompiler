// A field given to a call that refills it is emptied for the call: not when the callee may read it through a global (#2865)
class E { next: E | null; constructor(public v: number, next: E | null) { this.next = next; } }
class L { h: E | null = null; }
function cnt(e: E | null): number { let n = 0; while (e) { n++; e = e.next; } return n; }
let g = new L();
function reset() { g = new L(); }
function mk(n: E | null): E { return new E(cnt(g.h), n); }
function f(l: L) { l.h = mk(l.h); }
const a: (E | null)[] = [null];
function mkOfArray(n: E | null): E { return new E(cnt(a[0]), n); }
function k() { a[0] = mkOfArray(a[0]); }
function main() {
    reset();
    f(g); f(g); f(g);
    k(); k();
    print(g.h!.v, a[0]!.v);
}
