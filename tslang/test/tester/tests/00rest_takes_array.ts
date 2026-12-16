// #1531: a function with a rest parameter given for one that takes an array: the array is the rest array's only element,
// where it was taken for the rest array itself
let log = "";

interface Property { on: (a: any[]) => void }

interface Method { on(a: any[]): void }

class Base { on(a: any[]) { log += "base;"; } }

class Derived extends Base { on(...r: any[]) { log += `d${r.length};`; } }

class AsProperty implements Property { on(...r: any[]) { log += `p${r.length};`; } }

class AsMethod implements Method { on(...r: any[]) { log += `m${r.length};`; } }

class Item { n = "item"; }

function items(f: (a: Item, b: Item) => void) { f(new Item(), new Item()); }

function array(f: (a: any[]) => void) { f([1.5, 2.5, 3.5]); }

function count(...r: any[]) { log += `${r.length};`; }

function property(p: Property) { p.on([1.5, 2.5, 3.5]); }

function method(p: Method) { p.on([1.5, 2.5, 3.5]); }

function main() {
    array(count);
    array((...r: any[]) => { log += `${r.length};`; });
    array((...r: any[][]) => { log += `${r.length}${r[0].length};`; });
    assert(log == "1;1;13;", "a function");

    log = "";
    items((...r: Item[]) => { log += `${r.length}${r[1].n};`; });
    assert(log == "2item;", "objects");

    log = "";
    property({ on: (...r: any[]) => { log += `${r.length};`; } });
    method({ on(...r: any[]) { log += `${r.length};`; } });
    property(new AsProperty());
    method(new AsMethod());
    assert(log == "1;1;p1;m1;", "methods of an interface");

    log = "";
    const b: Base = new Derived();
    b.on([1.5, 2.5, 3.5]);
    assert(log == "d1;", "an override");

    print("done.");
}
