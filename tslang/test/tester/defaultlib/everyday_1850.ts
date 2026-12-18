// for...in over an enum (#1850), a field made optional by earlier elements of an array literal (#1851), an any holding
// undefined given for an optional union (#1852), a local function spreading a call of itself (#1853), Number("0b101")
// (#1854), +true (#1855), any | T is any (#1858), a destructured parameter with an empty default (#1859), static
// blocks after static initializers (#1860), a class expression given for a constructor (#1861), an array literal for
// Array<X> (#1863), dictionaries and generics of number | undefined (#1865), throw of an unknown (#1866), the value of
// yield* (#1868)

enum Dir {
    Up = "UP",
    Down = "DOWN"
}

function check(u: { name?: string }) {
    return u.name ?? "none";
}

function fmt(v: string | number | null | undefined): string {
    if (v == null) return "nil";
    return typeof v === "string" ? "s:" + v : "n";
}

function sum({ x = 2, y = 3 } = {}) {
    return x + y;
}

class C {
    static d = { level: 2 };
    static log: string[] = [];
    static {
        C.d.level = 3;
        C.log.push("block");
    }
}

class Box<T> {
    private vals: T[] = [];
    set(v: T | undefined) {
        if (v === undefined) return;
        this.vals.push(v);
    }
    get(i: number): T | undefined {
        return this.vals[i];
    }
}

function id<T>(v: T | undefined): T | undefined {
    return v;
}

function lastThrown(): number {
    let last: unknown;
    for (let i = 0; i < 2; i++) {
        try {
            throw new Error("e" + i);
        } catch (e) {
            last = e;
        }
    }

    throw last;
}

function* inner() {
    yield 1;
    yield 2;
    return "done";
}

function* outer() {
    const r = yield* inner();
    yield r;
}

function main() {
    // #1850
    const keys: string[] = [];
    for (const k in Dir) keys.push(k);
    assert(keys.join() == "Up,Down", "for...in enum");

    // #1851
    const names: string[] = [];
    for (const u of [{ name: "a" }, {}, { name: "b" }]) names.push(check(u));
    assert(names.join() == "a,none,b", "optional field across elements");

    // #1852
    const u: any = undefined;
    assert(fmt(u) == "nil" && fmt(undefined) == "nil", "any undefined to optional union");
    const s: any = "x";
    assert(fmt(s) == "s:x", "any string to optional union");

    // #1853
    function upTo(n: number): number[] {
        if (n <= 0) return [];
        return [...upTo(n - 1), n];
    }
    assert(upTo(3).join() == "1,2,3", "local recursive spread");

    // #1854
    assert(Number("0b101") == 5 && Number("0o17") == 15 && Number("0x1F") == 31, "radix prefixes");
    assert(isNaN(Number("0b")) && isNaN(Number("0b2")) && isNaN(Number("-0b1")) && Number(" 0B11 ") == 3, "radix prefix edges");
    assert(+"0b101" == 5 && +"" == 0 && +" 12 " == 12 && isNaN(+"abc") && parseFloat("0b101") == 0, "unary plus of text");

    // #1855
    const t = true;
    assert(+true == 1 && +t == 1 && +false == 0 && -true == -1, "+true");

    // #1858
    const o = { a: 1 };
    const v = ["a"].reduce((acc: any, k) => acc?.[k], o);
    assert(v == 1, "any | T");

    // #1859
    assert(sum() == 5 && sum({ x: 10 }) == 13, "empty default of a pattern");

    // #1860
    assert(C.d.level == 3 && C.log.join() == "block", "static block after static fields");

    // #1861
    const P = class {
        constructor(public x: number) {}
    };
    const make = <T,>(Ctor: new (x: number) => T, x: number) => new Ctor(x);
    assert(make(P, 3).x == 3, "class expression as constructor");

    // #1863
    const pairs: Array<[string, number]> = [["b", 2], ["a", 1]];
    assert(pairs[1][0] == "a" && pairs.length == 2, "array literal for Array<X>");

    // #1865
    const d: Record<string, number | undefined> = { a: 1, b: 2 };
    assert(d["a"] == 1 && d["b"] == 2 && JSON.stringify(d) == "{\"a\":1,\"b\":2}", "dictionary of number | undefined");
    const e: Record<string, number | undefined> = { a: 1, b: undefined };
    assert(JSON.stringify(e) == "{\"a\":1}", "undefined member left out");
    const b = new Box<number | undefined>();
    b.set(1);
    b.set(2);
    assert(b.get(0) == 1 && b.get(1) == 2, "generic of number | undefined");
    const x: number | undefined = 5;
    assert(id<number | undefined>(x) == 5, "T | undefined of an optional T");

    // #1866
    let message = "";
    try {
        lastThrown();
    } catch (err) {
        message = (err as Error).message;
    }
    assert(message == "e1", "throw of an unknown");

    // #1868
    assert([...outer()].join() == "1,2,done", "value of yield*");

    print("done.");
}
