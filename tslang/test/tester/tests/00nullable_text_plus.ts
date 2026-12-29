// a `string | null` or `string | undefined` beside a number, a boolean, a bigint, an `any` or another one: the text joined, a null
// added as 0, an undefined as NaN (#2720)
function num(s: string | null) { return s + 5; }
function left(n: number, s: string | null) { return n + s; }
function und(s: string | undefined) { return s + 5; }
function both(s: string | null | undefined) { return 1.5 + s; }
function flag(s: string | null, b: boolean) { return s + b; }
function big(s: string | null, b: bigint) { return s + b; }
function two(s: string | null, t: string | null) { return s + t; }
function box(s: string | null, a: any) { return s + a; }
function text(s: string | null) { return s + "!"; }
class C { s: string | null = null; add(n: number) { this.s += n; return this; } }
function grown(n: number) { let s: string | null = "q"; for (let i = 0; i < n; i++) s += i; return s; }

function main() {
    assert(`${num("a")} ${num("")} ${num(null)}` === "a5 5 5", "number");
    assert(`${left(1, "a")} ${left(1, null)}` === "1a 1", "number first");
    assert(`${und("a")} ${und(undefined)}` === "a5 NaN", "undefined");
    assert(`${both("a")} ${both(null)} ${both(undefined)}` === "1.5a 1.5 NaN", "both");
    assert(`${flag("a", true)} ${flag(null, true)}` === "atrue 1", "boolean");
    assert(big("a", 7n) === "a7", "bigint");
    assert(`${two("a", "b")} ${two("a", null)} ${two(null, "b")} ${two(null, null)}` === "ab anull nullb 0", "two");
    assert(`${box("a", 5)} ${box(null, "x")} ${box(null, 2)}` === "a5 nullx 2", "any");
    assert(`${text("a")} ${text(null)}` === "a! null!", "text");
    const c = new C(); c.add(1); assert(c.s === "1", "field " + c.s);
    c.s = "n"; c.add(1).add(2); assert(c.s === "n12", "field of a text");
    assert(grown(12) === "q01234567891011", "grown");
    print("done.");
}
