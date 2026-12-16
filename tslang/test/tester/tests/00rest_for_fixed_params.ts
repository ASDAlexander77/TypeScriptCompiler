// #1530: a function with a rest parameter given for a type with fixed parameters: the arguments are the rest array's elements
let log = "";

type Pair = (a: string, b: number) => void;

interface Two { on(a: string, b: number): void }

class Base { two(a: string, b: number) { log += "base;"; } }

class Derived extends Base {
    two(a: string, ...r: number[]) { log += `${a}${r.length}${r[0]};`; }
}

class AsTwo implements Two { on(...r: any[]) { log += `t${r.length};`; } }

function pair(f: Pair) { for (let i = 0; i < 2; i++) f("s" + i, 2.5); }

function none(f: () => void) { f(); }

function add(f: (a: number, b: number) => number): number { return f(1.5, 2.5); }

function named(...r: any[]) { log += `${r.length}${r[0]};`; }

function main() {
    pair((...r: any[]) => { log += `${r.length}${r[0]}${r[1]};`; });
    pair(named);
    assert(log == "2s02.5;2s12.5;2s0;2s1;", "a rest for two parameters");

    log = "";
    let k = 0;
    pair((a: string, ...r: any[]) => { k++; log += `${a}${r.length}${r[0]}${k};`; });
    pair((a: string, b: number, ...r: any[]) => { log += `${a}${b}${r.length};`; });
    assert(log == "s012.51;s112.52;s02.50;s12.50;", "after fixed parameters");

    log = "";
    pair((...r: [string, number]) => { log += `${r[0]}${r[1]};`; });
    none((...r: any[]) => { log += `${r.length};`; });
    assert(log == "s02.5;s12.5;0;", "a tuple, no arguments");

    assert(add((...r: number[]) => r[0] + r[1]) == 4, "a result");

    const named2 = named;
    log = "";
    pair(named2);
    assert(log == "2s0;2s1;", "a function value");

    log = "";
    const two: Two = new AsTwo();
    two.on("a", 1.5);
    const literal: Two = { on(...r: any[]) { log += `l${r.length};`; } };
    literal.on("a", 1.5);
    assert(log == "t2;l2;", "methods of an interface");

    log = "";
    const b: Base = new Derived();
    b.two("a", 1.5);
    assert(log == "a11.5;", "an override");

    print("done.");
}
