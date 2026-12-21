// f.call(thisArg, ...args) and f.apply(thisArg, args) of a function value (#2047): a function that declares `this` is
// given thisArg as it; any other ignores it (still evaluated), a closure too. It was "Can't resolve property 'call'".
function greet(this: { name: string }, g: string, p: string) { return `${g}, ${this.name}${p}`; }
function sum(...xs: number[]) { return xs.reduce((a, b) => a + b, 0); }

function main() {
    const o = { name: "Ann" };
    assert(greet.call(o, "Hi", "!") == "Hi, Ann!", "call with this");
    assert(greet.apply(o, ["Yo", "?"]) == "Yo, Ann?", "apply with this");

    const f = (a: number, b: number) => a * b;
    assert(f.call(undefined, 3, 4) == 12 && f.apply(null, [5, 6]) == 30, "arrow");
    assert(Math.max.apply(null, [1, 5, 3]) == 5, "Math.max.apply");
    assert(sum.call(null, 1, 2) == 3 && sum.apply(null, [4, 5, 6]) == 15 && sum.call(null) == 0, "rest");
    const xs = [7, 8];
    assert(sum.apply(null, xs) == 15, "apply of an array variable");

    let n = 0;
    const g = () => ++n;
    assert(g.call(null) == 1 && g.apply(undefined) == 2 && n == 2, "closure");

    let evaluated = 0;
    const thisArg = () => { evaluated++; return {}; };
    f.call(thisArg(), 1, 1);
    assert(evaluated == 1, "thisArg evaluated");
    print("done.");
}
