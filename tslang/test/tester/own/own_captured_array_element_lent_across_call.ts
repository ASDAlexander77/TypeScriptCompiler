// -mm=own (#1425): a local array a closure captures and only reads was taken for one a closure may give a new value
// (its declaration's count and its own `bs.push(...)` were taken for a closure's assignment), so an element of it lent
// to a call, with another call made between the read and that call, was refused ("'bs' is lent to 'use2', but is
// given a new value before the call takes it").
class B { v: number; constructor(v: number) { this.v = v; } }
@noinline function use2(b: B, k: number): number { return b.v + k; }
@noinline function mk(i: number): number { return i * 2; }
function twice(f: () => number): number { return f() + f(); }

function main() {
    const bs: B[] = [];
    for (let i = 0; i < 4; i++) bs.push(new B(i + 1));
    let s: number = 0;
    for (let i = 0; i < 4; i++) s += use2(bs[i], mk(i));
    s += twice(() => use2(bs[3], 100));
    bs.push(new B(5));
    s += use2(bs[4], mk(10));
    print(s);
}
