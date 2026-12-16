// A union of tuples or arrays: its elements, length, patterns, and the members a literal element or field tells apart (#1642)
type Reply = ["ok", string] | ["err", number];

function first(o: [string, number] | number[]) {
    return `${o[0]}/${o.length}`;
}

function pattern(o: [string, number] | number[]) {
    const [s, n = 7] = o;
    let a: string | number | undefined, b: number | undefined;
    [a, b] = o;
    return `${s},${n},${a},${b}`;
}

function optionalTuple(o?: [string, number]) {
    const z = o || [];
    const [s, n] = o || [];
    return `${z.length},${s},${n}`;
}

function longer(x: [string, number] | [number, string, string]) {
    const [a, , c = "none"] = x;
    return `${x.length},${a},${c}`;
}

function reply(x: Reply) {
    const [k, v] = x;
    const all = `${k},${v},`;
    if (x[0] === "ok") return all + x[1].length;
    return all + (x[1] + 1);
}

function bySwitch(x: Reply) {
    switch (x[0]) {
        case "ok": return x[1].length;
        case "err": return x[1] + 1;
    }

    return -1;
}

function parse(s: string): Reply {
    if (s.length > 2) return ["ok", s + ""];
    return ["err", s.length];
}

type P = [x: number, y: number] | [x: number, y: number, z: number];
function points(p: P) {
    const [x, y] = p;
    return x + y + p[0];
}

function literals() {
    type S = [string, 1 | 2];
    const s: S = ["q", 2];
    const m: ["a", number] = ["a", 5];
    const [k, n] = m;
    assert(s[1] == 2 && m[0] == "a" && m[1] == 5 && m.length == 2 && k == "a" && n == 5);
}

// two members of one tag value are both what the test leaves
type Result = { ok: true, v: string } | { ok: false, e: string } | { ok: false, code: number, e: string };
function result(x: Result) {
    if (!x.ok) {
        return "code" in x ? `${x.code}${x.e}` : x.e;
    }

    return x["v"];
}

type Shape = { k: "a", x: number } | { k: "b", y: string } | { k: "b", z: string, w: number };
function shape(v: Shape) {
    return v["k"] === "b" ? ("y" in v ? "y" : "z") : "x";
}

function main() {
    assert(first(["a", 1]) == "a/2" && first([5, 6, 7]) == "5/3");
    assert(pattern(["a", 1]) == "a,1,a,1");
    assert(pattern([5]) == "5,7,5,undefined");
    assert(optionalTuple(["a", 1]) == "2,a,1");
    assert(optionalTuple() == "0,undefined,undefined");
    assert(longer(["a", 1]) == "2,a,none" && longer([1, "b", "c"]) == "3,1,c");
    assert(reply(["ok", "yy"]) == "ok,yy,2" && reply(["err", 3]) == "err,3,4");
    assert(bySwitch(["ok", "yyy"]) == 3 && bySwitch(["err", 3]) == 4);
    assert(reply(parse("abcd")) == "ok,abcd,4" && reply(parse("a")) == "err,1,2");
    assert(points([1, 2]) == 4 && points([3, 4, 5]) == 10);
    literals();
    assert(result({ ok: true, v: "v" }) == "v" && result({ ok: false, e: "E" }) == "E" && result({ ok: false, code: 7, e: "F" }) == "7F");
    assert(shape({ k: "a", x: 1 }) == "x" && shape({ k: "b", y: "q" }) == "y" && shape({ k: "b", z: "q", w: 1 }) == "z");
    print("done.");
}

main();
