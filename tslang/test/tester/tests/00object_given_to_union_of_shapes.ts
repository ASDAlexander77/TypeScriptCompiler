// An object literal given to a union told apart by a literal field where nothing else says its type - pushed, returned by an
// arrow function's body, a parameter's default - is of the member it names (#2811)

type T = { t: "a"; v: string } | { t: "b"; v: string };
type Row = ["k", number] | ["j", string];

const y = "q" as string | undefined;

const make = (): T => ({ t: "b", v: y! });
const choose = (c: boolean): T => c ? { t: "b", v: y! } : { t: "a", v: "z" };
const tagOf = (p: T = { t: "b", v: y! }) => p.t;

class Holder {
    x: T = { t: "a", v: y! };
    tag(p: T = { t: "b", v: y! }) { return p.t; }
}

function main() {
    const out: T[] = [];
    if (y) out.push({ t: "b", v: y });
    out.push({ t: "a", v: y! });
    out.unshift({ t: "a", v: "first" });
    out.splice(1, 0, { t: "b", v: "second" });
    assert(out.length == 4, "added");
    assert(out[0].v == "first" && out[1].v == "second" && out[2].t == "b" && out[3].t == "a", "in their places");

    assert(make().t == "b" && make().v == "q", "the body of an arrow function");
    assert(choose(true).t == "b" && choose(false).v == "z", "one of two");
    assert(tagOf() == "b" && tagOf({ t: "a", v: "s" }) == "a", "a default");
    const h = new Holder();
    assert(h.x.t == "a" && h.tag() == "b", "in a class");

    const rows: Row[] = [];
    rows.push(["j", y!]);
    rows.push(["k", 1]);
    assert(rows[0][0] == "j" && rows[1][0] == "k", "tuples");
}

main();
print("done.");
