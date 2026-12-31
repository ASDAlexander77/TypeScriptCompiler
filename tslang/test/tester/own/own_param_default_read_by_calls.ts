// The object or list a parameter's default makes, given to calls that only read it (a method, a getter, a function, one
// overridden, one that calls itself), is freed when the function returns (#2895); one that a call keeps is not freed
// under it. Each step churns, so a value freed too early reads garbage.
class Box {
    t: number[];
    constructor(public s: string) { this.t = [s.length, 2]; }
    len(): number { return this.t.length + this.s.length; }
    name(): string { return this.s + "!"; }
    self(): Box { return this; }
    get first(): number { return this.t[0]; }
    down(n: number): number { return n > 0 ? this.down(n - 1) + 1 : this.t[1]; }
}
class Wide extends Box { constructor(s: string) { super(s); } len(): number { return this.t.length + 100; } }
class Keeper {
    all: Box[] = [];
    keep(b: Box): number { this.all.push(b); return this.all.length; }
}
function text(i: number): string { return "s" + i; }
function churn() { const junk: Box[] = []; for (let i = 0; i < 16; i++) junk.push(new Box("zzzz" + i)); }
function uses(b: Box, k: number): number { return b.t.length + k; }
function twice(b: Box): number { return uses(b, 1) + uses(b, 2); }

function methods(b: Box = new Box(text(1))): number { const n = b.len(); churn(); return n + b.name().length + b.first + b.down(3); }
function given(b: Box = new Box(text(22))): number { const n = twice(b); churn(); return n + uses(b, 0); }
function overridden(b: Box = new Wide(text(1))): number { churn(); return b.len(); }
function list(xs: number[] = [1, 2]): number { churn(); return xs.length + xs[1]; }
function listOf(i: number, xs: number[] = [i, 2]): number { churn(); let t = 0; for (const x of xs) t += x; return t; }
function keeps(k: Keeper, b: Box = new Box(text(7))): number { return k.keep(b); }

function main() {
    let ok = 0;
    for (let i = 0; i < 200; i++) {
        if (methods() == 4 + 3 + 2 + 5 && methods(new Box("abcd")) == 6 + 5 + 4 + 5) ok++;
        if (given() == 9 && given(new Box("a")) == 9) ok++;
        if (overridden() == 102 && overridden(new Box("abc")) == 5) ok++;
        if (list() == 4 && list([5, 6, 7]) == 9) ok++;
        if (listOf(i) == i + 2 && listOf(i, [i, i, 1]) == i + i + 1) ok++;
        const k = new Keeper();
        keeps(k);
        keeps(k, new Box(text(8)));
        churn();
        if (k.all[0].s == "s7" && k.all[1].s == "s8") ok++;
    }
    assert(ok == 200 * 6, "ok");
    print("done.");
}
main();
