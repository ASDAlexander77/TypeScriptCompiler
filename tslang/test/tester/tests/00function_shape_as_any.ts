// A function of an object shape given as one of `any`, and the other way (#2741)
let got = "";
function put(text: string) { got += text + ";"; }

type A = (p: any) => void;
type A2 = (a: any, b: any) => void;
type U = (p: unknown) => void;
class C { base = 7; m(p: { n: number }) { put(`${this.base + p.n}`); } }
class P { n: string; constructor(n: string) { this.n = n; } }

function on<K>(k: K, f: (a: string) => void): A { return f as A; }

function each<K>(k: K, f: (a: number[]) => void): A { return f as A; }

function main() {
    const listeners: A[] = [];
    listeners.push((p: { n: string }) => put(`${"n"} ${p.n}`));
    listeners.push((p: { n: string }) => put(`${"m"} ${p.n.length}`));
    for (const l of listeners) l({ n: "one" });
    let text = "";
    const closure: A = (p: { x: number; y: string }) => { text += p.y + p.x; };
    closure({ x: 1, y: "y" });
    closure({ x: 2, y: "z" });
    put(`${text}`);
    const second: A2 = (a: number, p: { n: string }) => put(`${a} ${p.n}`);
    second(1, { n: "second" });
    const nested: A = (p: { a: { b: number } }) => put(`${p.a.b}`);
    nested({ a: { b: 7 } });
    const c = new C();
    const method: A = (p) => c.m(p);
    method({ n: 5 });
    const instance: A = (p: P) => put(`${p.n}`);
    instance(new P("c"));
    const array: A = (p: number[]) => put(`${p.length}`);
    array([1, 2, 3]);
    const unknowns: U = ((p: { n: string }) => put(`${"u"} ${p.n}`)) as U;
    unknowns({ n: "x" });
    // an `any` made a string by the adapter, first met in a generic function's instance (#2747)
    on(1, n => put(`${n}`))("text");
    // ...or an array (its elements are read by a loop of the adapter)
    each("k", l => put(`${l.length}`))([1, 2]);
    each("k", l => put(`${l.length}`))([]);
    assert(got == "n one;m 3;y1z2;1 second;7;12;c;3;u x;text;2;0;", got);
    print("done.");
}

main();
