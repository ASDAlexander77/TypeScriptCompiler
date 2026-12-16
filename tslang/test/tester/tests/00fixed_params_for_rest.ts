// #1532: a method with fixed parameters called through a rest parameter of its base or interface: each parameter is an
// element of the rest array, where the first one was given the array
let log = "";

interface Method { on(...r: any[]): void }

interface Property { on: (...r: any[]) => void }

interface After { add(a: string, ...r: number[]): number }

class Base { on(...r: any[]) { log += "base;"; } add(a: string, ...r: number[]): number { return 0; } }

class One extends Base { on(a: any) { log += `${a};`; } add(a: string, b: number): number { return b; } }

class Two extends Base { on(a: any, b: any) { log += `${a}${b};`; } add(a: string, b: number, c: number): number { return b + c; } }

class Optional extends Base { on(a: any, b: any, c?: number) { log += `${a}${b}${c === undefined};`; } }

class Nothing extends Base { on() { log += "none;"; } add(a: string): number { return 7.5; } }

class AsMethod implements Method { v = "v"; on(a: any, b: any) { log += `${this.v}${a}${b};`; } }

class AsProperty implements Property { v = "w"; on(a: any) { log += `${this.v}${a};`; } }

class AsOptional implements Method { on(a: any, b?: number, c?: number) { log += `${a}${b}${c === undefined};`; } }

class AsAfter implements After { add(a: string, b: number, c: number) { return b + c; } }

class AsFewer implements After { add(a: string) { return 7.5; } }

function callback(f: (...r: any[]) => void) { f("q", 1.5); }

function base(b: Base): number { b.on("q", 1.5); return b.add("a", 1.5, 2.5); }

function method(m: Method) { m.on("q", 1.5); }

function property(p: Property) { p.on("q", 1.5); }

function after(a: After): number { return a.add("a", 1.5, 2.5); }

function main() {
    assert(base(new One()) == 1.5, "one");
    assert(base(new Two()) == 4, "two");
    base(new Optional());
    assert(base(new Nothing()) == 7.5, "none");
    assert(log == "q;q1.5;q1.5true;none;", "overrides");

    log = "";
    method(new AsMethod());
    property(new AsProperty());
    method(new AsOptional());
    assert(log == "vq1.5;wq;q1.5true;", "a class's methods for an interface");
    assert(after(new AsAfter()) == 4, "after a fixed parameter");
    assert(after(new AsFewer()) == 7.5, "fewer than the fixed ones and the rest");

    log = "";
    let k = 1;
    method({ on(a: any) { log += `${a};`; } });
    method({ on(a: any, b: any) { log += `${a}${b}${k};`; } });
    property({ on: (a: any) => { log += `${a}${k};`; } });
    assert(log == "q;q1.51;q1;", "an object's methods");

    log = "";
    callback((a: any, b: any, c?: number) => { log += `${a}${b}${c === undefined};`; });
    callback((a: any, b?: number, c?: string) => { log += `${a}${b === undefined}${c === undefined};`; });
    assert(log == "q1.5true;qfalsetrue;", "an optional parameter past the end");

    print("done.");
}
