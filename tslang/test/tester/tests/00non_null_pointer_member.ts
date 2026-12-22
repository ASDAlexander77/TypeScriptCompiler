// `w!` of a type whose null is its own pointer is the type itself (#2396, #2397), as `n!` of a `number | null` is: a
// `const s = w!` stayed `string | null`, and `s.length + s` of it was the number alone.
class C { constructor(public n: number) {} }
interface P { a: number }

function str(n: boolean): string | null { return n ? null : "hi"; }
function arr(n: boolean): number[] | null { return n ? null : [1, 2]; }
function inst(n: boolean): C | null { return n ? null : new C(3); }
function obj(n: boolean): P | null { return n ? null : { a: 4 }; }

function main() {
    const s = str(false)!;
    assert(s.length + s == "2hi");
    assert(s + s.length == "hi2");
    assert(`${s.length}${s}` == "2hi");
    const both = [s, s + 1];
    assert(both[0] == "hi" && both[1] == "hi1");

    const c = s.length > 1 ? s : null;
    const r = c!;
    assert(r.length + r == "2hi");

    const a = arr(false)!;
    a.push(3);
    assert(a.length == 3 && a[2] == 3);
    assert(inst(false)!.n == 3);
    assert(obj(false)!.a == 4);
}

main();
print("done.");
