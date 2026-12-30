// a null held as `T | null` and given to a union of more kinds is that union's null (#2779)
class C { a: number = 1; }
class D { d = 2; }
interface I { a: number }
type O = { a: number, b?: string };

function object(x: O | null): string { const y: O | string | null = x; return (y === null ? "null" : "set") + (y ? 1 : 0) + `${y == null}`; }
function objects(x: O | null): string { const y: O | { p: string } | null = x; return (y === null ? "null" : "set") + (y ? 1 : 0); }
function instance(x: C | null): string { const y: C | string | null = x; return (y === null ? "null" : "set") + (y instanceof C) + (y instanceof D); }
function instances(x: C | null): string { const y: C | D | null = x; return (y === null ? "null" : "set") + (y instanceof C) + (y instanceof D); }
function counted(x: C | null): string { const y: C | number | null = x; return (y === null ? "null" : "set") + (y instanceof C); }
function seen(x: I | null): string { const y: I | string | null = x; return (y === null ? "null" : "set") + (y ? 1 : 0); }
function seenNumber(x: I | null): string { const y: I | number | null = x; return (y === null ? "null" : "set") + (y ? 1 : 0); }
function text(x: string | null): string { const y: string | number | null = x; return (y === null ? "null" : "set") + `${y}`; }
function list(x: number[] | null): string { const y: number[] | string | null = x; return y === null ? "null" : `${y}`; }

for (let i = 0; i < 5; i++) {
    assert(object(null) == "null0true" && object({ a: 1 }) == "set1false");
    assert(objects(null) == "null0" && objects({ a: 1 }) == "set1");
    assert(instance(null) == "nullfalsefalse" && instance(new C()) == "settruefalse");
    assert(instances(null) == "nullfalsefalse" && instances(new C()) == "settruefalse");
    assert(counted(null) == "nullfalse" && counted(new C()) == "settrue");
    assert(seen(null) == "null0" && seen(new C()) == "set1");
    assert(seenNumber(null) == "null0" && seenNumber(new C()) == "set1");
    assert(text(null) == "nullnull" && text("t") == "sett");
    assert(list(null) == "null" && list([1, 2]) == "1,2");
}
print("done.");
