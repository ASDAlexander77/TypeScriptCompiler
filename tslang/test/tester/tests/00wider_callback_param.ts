// #1526: a function whose parameter takes a wider type than it is given stands in for one of the narrower type: `any` and
// `unknown` for anything, a union for its members, a string for its literals
let log = "";

interface Handler { on: (s: string) => void }

interface Methods { on(s: string): void; sum(n: number, m: number): number }

interface Prints { on(s: string): void }

interface Sides { on: (s: "left" | "right") => void }

type Shape = { on: (s: string) => void };

function text(f: (s: string) => void) { f("q"); }

function result(f: (s: string) => string): string { return f("q"); }

function half(f: (n: number) => number): number { return f(2.5); }

function side(f: (s: "left" | "right") => void) { f("right"); }

function count(f: (n: int) => void) { f(4); }

function takesAny(a: any) { log += `${a};`; }

function takesUnion(a: string | number) { log += `${a};`; }

function handler(h: Handler) { h.on("h"); }

function methods(m: Methods): number { m.on("m"); return m.sum(2.5, 1); }

function prints(p: Prints) { p.on("p"); }

function sides(s: Sides) { s.on("left"); }

function shape(s: Shape) { s.on("s"); }

class Printer implements Prints {
    on(a: any) { log += `${a};`; }
}

function main() {
    text(takesAny);
    text(takesUnion);
    text((a: any) => { log += `${a};`; });
    text((a: unknown) => { log += `${a as string};`; });
    text((a: string | number) => { log += `${a};`; });
    text((a: string | null) => { log += `${a};`; });
    assert(log == "q;q;q;q;q;q;", "a string");

    assert(result((a: any) => a) == "q", "a result");
    assert(half((a: any) => 1.5) == 1.5, "a number");
    assert(half((a: number | string) => typeof a == "number" ? a / 2 : 0) == 1.25, "a number in a union");

    log = "";
    side((a: string) => { log += `${a};`; });
    side((a: "left" | "right" | "top") => { log += `${a};`; });
    count((a: number | string) => { log += `${a};`; });
    assert(log == "right;right;4;", "literals, an integer");

    log = "";
    let k = 1;
    const f: (s: string) => void = (a: any) => { log += `${a}${k};`; };
    f("v");
    assert(log == "v1;", "a closure in a variable");

    log = "";
    handler({ on: (a: any) => { log += `${a};`; } });
    handler({ on: (a: string | number) => { log += `${a}${k};`; } });
    handler({ on(a: any) { log += `${a};`; } });
    prints(new Printer());
    assert(log == "h;h1;h;p;", "an interface's property");

    log = "";
    assert(methods({ on(a: any) { log += `${a};`; }, sum: (n: any) => 7.5 }) == 7.5, "an interface's method, fewer parameters");
    assert(methods({ on: (a: string | null) => { log += `${a}${k};`; }, sum(n: number | string, m: unknown) { return 1.5; } }) == 1.5,
        "an interface's method");
    assert(log == "m;m1;", "the methods called");

    log = "";
    sides({ on: (a: string) => { log += `${a};`; } });
    shape({ on: (a: any) => { log += `${a};`; } });
    assert(log == "left;s;", "literals in an interface, an object type");

    print("done.");
}
