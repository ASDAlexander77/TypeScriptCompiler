// A function given to an interface with a call signature and fields - a function that carries a field - is an object
// of `.call` and the fields: it was "invalid cast" (#1885)
interface Formatter {
    (v: number): string;
    prefix: string;
}

function mkFmt(prefix: string): Formatter {
    const f = ((v: number) => prefix + v) as Formatter;
    f.prefix = "p:" + prefix;
    return f;
}

interface Counter {
    (): number;
    count: number;
}

function make(): Counter {
    const c = (() => ++c.count) as Counter;
    c.count = 0;
    return c;
}

function main() {
    const f = mkFmt("$");
    assert(f(3) == "$3" && f.prefix == "p:$", "formatter");

    const c = make();
    c();
    c();
    assert(c.count == 2 && c() == 3, "counter");

    print("done.");
}
