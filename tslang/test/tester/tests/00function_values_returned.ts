// What an arrow returns, and a value typed `Function` (#1651, #1652, #1655)
function getter(r: number | undefined): () => number {
    const f = () => r!;
    return f;
}

function call(f: () => number) {
    return f() + 1;
}

// a `Function` as a function type, and what one that returns nothing gives
let seen = 0;
const named: Function = (n: number) => { seen += n; };
function callAsVoid(g: Function) {
    (g as (...a: any[]) => void)(1);
}

function callAsNumber(g: Function) {
    const t = g as (n: number) => number;
    return t(1);
}

function resultOf(g: Function) {
    return g(1) === undefined;
}

function add(n: number) {
    seen += n;
}

// one of two tuples
type Reply = ["ok", string] | ["err", number];
function parse(s: string): Reply {
    return s.length > 2 ? ["ok", s + ""] : ["err", s.length];
}

const short = (s: string): Reply => s.length > 2 ? ["ok", s + "!"] : ["err", s.length];

// a tuple made in a branch holds what the branch made: read after other strings are made in its place
function pair(s: string, c: boolean) {
    const p: [string, string] = c ? [s + "!", "k" + s] : [s + "?", "n" + s];
    let other = "";
    for (let i = 0; i < 4; i++) other = other + "#" + i;
    return p[0] + p[1] + other.length;
}

function maybe(s: string): [string, number] | undefined {
    return s.length > 2 ? [s + "!", 1] : undefined;
}

function main() {
    for (let i = 0; i < 20; i++) {
        assert(pair("ab" + i, true) == "ab" + i + "!kab" + i + "8" && pair("cd" + i, false) == "cd" + i + "?ncd" + i + "8");
        const m = maybe("m" + i + "xx");
        assert(m![0] == "m" + i + "xx!" && m![1] == 1 && maybe("z") === undefined);
        const w = i % 2 == 0 ? short("w" + i + "ww") : parse("v");
        assert(w[0] == (i % 2 == 0 ? "ok" : "err"));
    }

    assert(getter(3)() == 3);
    const z: number | undefined = 4;
    const k: { n?: number; s?: string } = { n: 2, s: "q" };
    assert(call(() => z!) == 5 && call(() => k.n!) == 3 && call(() => { return k.n!; }) == 3);
    const s = () => k.s!;
    assert(s().length == 1);

    for (let i = 0; i < 3; i++) {
        callAsVoid((n: number) => add(n));
        callAsVoid((n: number) => n + 1);
        callAsVoid((n: number) => "text" + n);
    }

    named(10);
    assert(seen == 13 && typeof named == "function");
    assert(callAsNumber((n: number) => n + 1) == 2);
    assert(resultOf((n: number) => add(n)) && resultOf((n: number) => { add(n); }) && !resultOf((n: number) => n));

    const a = parse("abcd"), b = parse("a");
    assert(a[0] == "ok" && a[1] == "abcd" && b[0] == "err" && b[1] == 1);
    assert(short("xyz")[1] == "xyz!" && short("x")[1] == 1);
    print("done.");
}

main();
