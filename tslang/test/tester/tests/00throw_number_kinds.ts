// What is thrown is the JavaScript value: the `index` of `s.length`, an i8, an f16 were refused ("Not supported type in
// throw"), as were a character, a function and a `number | undefined`; an integer over 32 bits was caught as a bigint

enum Big { A = 5000000000 }

function kind(run: () => void): string {
    try {
        run();
    } catch (e) {
        const t = typeof e;
        return (t === "number" ? "number " : t === "string" ? "string " : t === "bigint" ? "bigint " : t === "function" ? "function " : "other ")
            + (t === "function" ? "" : `${e}`);
    }

    return "nothing";
}

// a typed clause takes it
function plusOne(run: () => void): number {
    try {
        run();
    } catch (e: number) {
        return e + 1;
    }

    return -1;
}

function thrownText(n: number): string {
    try {
        const s = "text" + n;
        if (n > 1) throw s[n];
        throw s.length;
    } catch (e) {
        return `${e}`;
    }
}

function maybe(n: number): number | undefined {
    return n > 0 ? n : undefined;
}

function* lengths(s: string) {
    yield 1;
    throw s.length;
}

function main() {
    const s = "abc" + 1;
    const a = [1, 2, 3];
    const big = 5000000000;

    // number kinds
    assert(kind(() => { throw s.length; }) == "number 4", "s.length");
    assert(kind(() => { throw a.length; }) == "number 3", "a.length");
    assert(kind(() => { throw s.length + 1; }) == "number 5", "s.length + 1");
    assert(kind(() => { throw -s.length; }) == "number -4", "-s.length");
    assert(kind(() => { throw s.length > 2 ? s.length : 0; }) == "number 4", "c ? s.length : 0");
    assert(kind(() => { throw <i8>-3; }) == "number -3", "i8");
    assert(kind(() => { throw <u8>200; }) == "number 200", "u8");
    assert(kind(() => { throw <i16>-300; }) == "number -300", "i16");
    assert(kind(() => { throw <u16>60000; }) == "number 60000", "u16");
    assert(kind(() => { throw <f16>1.5; }) == "number 1.5", "f16");
    assert(kind(() => { throw big; }) == "number 5000000000", "over 32 bits");
    assert(kind(() => { throw Big.A; }) == "number 5000000000", "enum over 32 bits");
    assert(kind(() => { throw 5n; }) == "bigint 5", "a bigint stays one");

    // caught as a number
    assert(plusOne(() => { throw s.length; }) == 5, "catch s.length");
    assert(plusOne(() => { throw <i8>-3; }) == -2, "catch i8");
    assert(plusOne(() => { throw <f16>1.5; }) == 2.5, "catch f16");
    assert(plusOne(() => { throw big; }) == 5000000001, "catch over 32 bits");

    // a character is a string
    assert(kind(() => { throw s[0]; }) == "string a", "s[0]");
    assert(kind(() => { for (const c of s) throw c; }) == "string a", "for of");

    // boxed as an object is
    assert(kind(() => { throw () => 1; }) == "function ", "a function");
    assert(kind(() => { const n = s.length; const g = () => n; throw g; }) == "function ", "a closure");
    let isSymbol = false;
    try { throw Symbol("a"); } catch (e) { isSymbol = typeof e === "symbol"; }
    assert(isSymbol, "a symbol");
    assert(kind(() => { throw maybe(2); }) == "number 2", "number | undefined");
    assert(kind(() => { throw maybe(0); }) == "other undefined", "undefined");

    let texts = "";
    for (let i = 0; i < 4; i++) texts += thrownText(i) + ",";
    assert(texts == "5,5,x,t,", texts);

    let seen = 0;
    try {
        for (const v of lengths(s)) seen += v;
    } catch (e: number) {
        seen += e * 10;
    }

    assert(seen == 41, "a generator");

    // caught, and thrown again
    let again = 0;
    try {
        try {
            throw s.length;
        } catch (e) {
            throw e;
        }
    } catch (e) {
        again = <number>e;
    }

    assert(again == 4, "thrown again");

    print("done.");
}
