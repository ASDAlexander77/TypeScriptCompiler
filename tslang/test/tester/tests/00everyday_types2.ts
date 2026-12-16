// More everyday programs: a tagged union's field (#1604), a constraint's number in a nested literal (#1594), a global arrow read
// in an arrow of its own (#1608), entries (#1609), symbols as keys (#1613), instanceof Array (#1614), optional methods (#1615)

type Result = { ok: true, value: number } | { ok: false, error: string };

function parse(b: boolean): Result {
    return b ? { ok: true, value: 4 } : { ok: false, error: "bad" };
}

type Kinds = { kind: "a", x: number } | { kind: "b", y: string };

function tags() {
    let text = "";
    for (const b of [true, false]) {
        const r = parse(b);
        if (r.ok) {
            text += r.value;
        } else {
            text += r.error;
        }

        text += r.ok ? "+" : "-";
        const isOk = r.ok;
        assert(isOk == b && !r.ok == !b);
    }

    assert(text == "4+bad-");

    const names = { a: 1, b: 2 };
    const u: Kinds = { kind: "b", y: "q" };
    function nameOf(k: Kinds) {
        return names[k.kind];
    }

    assert(nameOf(u) == 2 && nameOf({ kind: "a", x: 1 }) == 1);
}

interface HasCount {
    c: number;
}

interface Holder<T> {
    props: T;
}

function half<T extends HasCount>(h: Holder<T>) {
    return h.props.c / 2;
}

const count = (n: number): number => {
    const next = () => count(n - 1);
    return n == 0 ? 0 : next() + 1;
};

function entries() {
    let text = "";
    for (const [k, v] of Object.entries({ a: 1, b: 2 })) {
        text += k + v * 2;
    }

    assert(text == "a2b4");
}

const moduleSymbol = Symbol("m");
const keyedBySymbol = { [moduleSymbol]: 1, b: 2 };

function symbols() {
    assert(moduleSymbol in keyedBySymbol && "b" in keyedBySymbol && !("c" in keyedBySymbol));
    const s = Symbol("s");
    const o = { [s]: 1, b: 2 };
    let keys = "";
    for (const k in o) {
        keys += k;
    }

    assert(keys == "b" && Object.keys(o).length == 1 && o[s] == 1);
}

function isArray(x: number[] | string) {
    return x instanceof Array ? x.length : -1;
}

interface Plugin1 {
    name: string;
    run?(x: number): number;
}

class Adder implements Plugin1 {
    name = "adder";
    by = 3;
    run(x: number) {
        return x + this.by;
    }
}

class Nothing implements Plugin1 {
    name = "nothing";
}

function optionalMethods() {
    const plugins: Plugin1[] = [{ name: "none" }, { name: "twice", run(x) { return x * 2; } }, new Adder(), new Nothing()];
    let v = 5;
    for (const p of plugins) {
        v = p.run?.(v) ?? v;
    }

    assert(v == 13);
    assert((plugins[0].run?.(1) ?? -1) == -1 && (plugins[3].run?.(1) ?? -1) == -1);
}

function main() {
    tags();
    assert(half({ props: { c: 1 } }) == 0.5);
    assert(count(3) == 3);
    assert((!!"" || "def") == "def" && !"" && !!"a");
    entries();
    symbols();
    const a = [1, 2];
    assert(a instanceof Array && isArray([1, 2, 3]) == 3 && isArray("x") == -1);
    optionalMethods();
    print("done.");
}
