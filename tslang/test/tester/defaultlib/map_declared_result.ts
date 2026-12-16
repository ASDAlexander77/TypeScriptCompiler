// #1568: the type declared for a variable reached the array its value is a `map` of: the array was read as one of that type
// and the result was garbage. #1557: an untyped callback returns the element of the array asked for
interface Named { k: string }

function zip<A, B>(a: A[], b: B[]): [A, B][] { return a.map((x, i) => [x, b[i]]); }

const pairs = (a: string[], n: number): [string, number][] => a.map(x => [x, n]);

function* firsts(xs: number[]) {
    for (let i = 0; i < xs.length; i++) {
        const r: [number, string][] = xs.map(x => [x, "s"]);
        yield r[i][0];
    }
}

function typed() {
    const p: [string, number][] = ["a", "bb"].map((k): [string, number] => [k, k.length]);
    assert(p.length == 2 && p[1][0] == "bb" && p[1][1] == 2, "a callback that says its result");

    const n: number[][] = [1, 2].map(x => [x, x + 1]);
    assert(n[1][0] == 2 && n[1][1] == 3, "arrays of arrays");

    const o: { k: string }[] = ["a", "b"].map(k => ({ k }));
    assert(o[1].k == "b", "objects");
}

function untyped() {
    const r: [number, string][] = [1.5, 2.5].map(x => [x, "s"]);
    assert(r[1][0] == 2.5 && r[1][1] == "s", "a pair");

    const s: [number, string][] = [1, 2].map(x => { if (x > 1) return [x, "big"]; return [x, "small"]; });
    assert(s[0][1] == "small" && s[1][1] == "big", "returns of a block");

    const t: { k: string, v?: number }[] = ["a"].map(k => ({ k }));
    assert(t[0].k == "a" && t[0].v === undefined, "an optional field not given");

    const i: Named[] = ["a", "b"].map(k => ({ k }));
    assert(i[1].k == "b", "an interface");

    const z = zip([1, 2], ["x", "y"]);
    assert(z[1][0] == 2 && z[1][1] == "y", "a generic function's result");
    assert(pairs(["q"], 3)[0][1] == 3, "a captured value");
}

function main() {
    typed();
    untyped();

    let sum = 0.0;
    for (const v of firsts([1.5, 2.5])) sum += v;
    assert(sum == 4, "in a generator");

    const m = new Map(["a", "bb"].map((k): [string, number] => [k, k.length]));
    assert(m.get("bb") == 2, "a Map of typed pairs");
    const u = new Map<string, number>(["a", "bb"].map(k => [k, k.length]));
    assert(u.get("bb") == 2, "a Map of pairs");

    // #1559: objects beside other kinds
    assert(JSON.stringify([1, { d: "x" }]) == "[1,{\"d\":\"x\"}]", "JSON of a number and an object");
    assert(JSON.stringify({ a: [1, "b", { c: [true] }] }) == "{\"a\":[1,\"b\",{\"c\":[true]}]}", "JSON of three kinds");

    print("done.");
}
