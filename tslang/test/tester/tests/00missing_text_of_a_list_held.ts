// A text missing from a list that is taken apart is undefined: given to an optional parameter it counted as given, its default
// was not taken, and it printed as null (#3049)
const opt = (s?: string) => s === undefined ? "none" : s;
const dfl = (s = "$") => s;
const uni = (s: string | number | undefined) => s === undefined ? "none" : typeof s;
const nul = (s: string | null | undefined) => s === undefined ? "undef" : s === null ? "null" : s;

function list(...xs: string[]) {
    return xs;
}

function second([p, q]: string[]) {
    return opt(q) + dfl(q);
}

function main() {
    const [n, a] = list("m");
    assert(opt(a) == "none" && dfl(a) == "$" && uni(a) == "none" && nul(a) == "undef", "missing, as an argument");
    assert(opt(n) == "m" && dfl(n) == "m" && uni(n) == "string" && nul(n) == "m", "there, as an argument");
    assert(`${a}` == "undefined" && "x" + a == "xundefined", "as a text");

    const o: { s?: string } = { s: a };
    assert(o.s === undefined && (o.s ?? "d") == "d", "in a field");
    let x: string | undefined = a;
    assert(x === undefined && (x ?? "d") == "d", "in a variable");
    const back = ((): string | undefined => a)();
    assert(back === undefined, "returned");
    assert(!a && a == null && (a || "or") == "or", "asked");
    assert(second(list("k")) == "none$" && second(list("k", "v")) == "vv", "a parameter taken apart");

    let found = "";
    for (const [k, v] of [list("a", "1"), list("b")]) {
        found += k + opt(v) + dfl(v) + ";";
    }
    assert(found == "a11;bnone$;", "in a loop");

    let [p, q] = list("1", "2");
    const t = p;
    p = q;
    q = t;
    const plain: string = p;
    assert(p + q == "21" && plain.length == 1, "used as texts");
    print("done.");
}

main();
