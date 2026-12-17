// A type alias of a union that holds an array of itself (#1616)
type J = string | number | J[];
type Flags = boolean | Flags[];
type Maybe = null | Maybe[];
type Deep = Deep[];
type Words = string | Array<Words>;
type Names = string | readonly Names[];
type Part = string | Box | Part[];

class Box {
    parts: Part[] = [];
}

// an alias a class it names has an array of: the alias is not recursive itself (TypeScript's noAsConstNameLookup)
type Cleaner = <W>(runner: Runner<W>) => void;
class Runner<W> {
    private readonly cleaners: Cleaner[] = [];
    run() {
        let n = 0;
        for (const c of this.cleaners) n++;
        return n;
    }
}

function depth(j: J): number {
    if (typeof j == "string" || typeof j == "number") return 0;
    let d = 0;
    for (const e of j) {
        const k = depth(e);
        if (k > d) d = k;
    }

    return d + 1;
}

function make(n: number): J {
    return n == 0 ? "s" + n : [make(n - 1), n, "t" + n];
}

function sum(j: J): number {
    if (typeof j == "number") return j;
    if (typeof j == "string") return j.length;
    let r = 0;
    for (let i = 0; i < j.length; i++) r += sum(j[i]);
    return r;
}

function count(j: J) {
    if (typeof j !== "string" && typeof j !== "number") return j.length;
    return -1;
}

function text(j: J): string {
    return "" + j;
}

// two tests of a value, neither of them true: what both leave
function first(u: string | number | number[]) {
    if (typeof u == "string" || typeof u == "number") return 0;
    return u[0];
}

function main() {
    const j: J = [1, "a", [2, ["b" + 1]]];
    assert(depth(j) == 3 && depth("x") == 0 && depth([]) == 1 && depth([[]]) == 2);
    assert(text(j) == "1,a,2,b1" && text(5) == "5" && text([]) == "");
    assert(count([1, [2]]) == 2 && count("a") == -1 && first([4]) == 4);

    let total = 0;
    for (let i = 0; i < 50; i++) total += sum(make(5));
    assert(total == 1350);

    let z: J = "s";
    z = 5;
    assert(sum(z) == 5);
    z = ["q", [1]];
    assert(sum(z) == 2 && depth(z) == 2);

    const pushed: J[] = [];
    pushed.push("a", [1, "b"]);
    pushed.unshift([2, [3]]);
    pushed.splice(1, 1, [[4]]);
    assert(pushed.length == 3 && "" + pushed == "2,3,4,1,b");
    const box = new Box();
    box.parts.push("a", ["b", ["c"]]);
    assert(box.parts.length == 2 && new Runner<string>().run() == 0);

    const f: Flags = [true, [false]];
    const m: Maybe = [null, [null]];
    const d: Deep = [[], [[]]];
    const w: Words = ["a", ["b"]];
    const n: Names = ["a", ["b"]];
    assert(d.length == 2 && d[1].length == 1 && m !== null && m.length == 2);
    assert(typeof f != "boolean" && f.length == 2 && "" + w == "a,b" && "" + n == "a,b");
    print("done.");
}

main();
