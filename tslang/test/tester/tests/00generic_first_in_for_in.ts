// A generic class or function first used inside a `for...in` over a type parameter: its generators, object literals and arrows
// were named for the field the loop's body was made for, and had another type where they were used elsewhere ("'ts.Call' op
// result type mismatch", #2924)
class Items<T> {
    list: T[] = [];
    add(v: T): this { this.list.push(v); return this; }
    values() { return this.iterate(); }
    private *iterate() { for (const v of this.list) { yield v; } }
    pair() { return { first: this.list[0], count: this.list.length }; }
    twice() { return this.list.map((v) => ({ v: v })); }
}

class Holder<T> {
    items: Items<T> = new Items<T>();
}

function* counted<T>(v: T) { yield v; yield v; }

function wrap<T>(v: T) { return { v: v, get: () => v }; }

// each field's value, and then something made for all of them
function walk<T>(v: T, depth: number): string {
    let text = "";
    if (typeof v == "object") {
        for (const key in v) {
            text += key + "(" + walk(v[key]!, depth + 1) + ")";
        }
    }

    return text + made(depth);
}

function made<W = string>(depth: number): string {
    const h = new Holder<int>();
    h.items.add(depth).add(7);
    let sum = 0;
    for (const x of h.items.values()) sum += x;
    for (const x of counted(depth)) sum += x;
    const p = h.items.pair();
    const w = wrap(depth);
    let all = 0;
    for (const t of h.items.twice()) all += t.v;
    return `${sum}/${p.first}/${p.count}/${w.v}/${w.get()}/${all}`;
}

// a generic declared in the loop's own body is still each copy's own
function local<T>(v: T): string {
    let text = "";
    for (const key in v) {
        const show = <U>(u: U) => key + "=" + u;
        text += show(v[key]) + ";";
    }

    return text;
}

// an arrow given to a generic declared elsewhere is the copy's own too: it says its own key
function each<T>(list: T[], f: (v: T) => string): string {
    let text = "";
    for (const v of list) text += f(v);
    return text;
}

function given<T>(v: T): string {
    let text = "";
    for (const key in v) {
        text += each([1, 2], (n) => key + n) + ";" + each(["p"], (s) => { const o = { key: key, s: s }; return o.key + o.s; }) + " ";
    }

    return text;
}

function main() {
    print(walk({ a: 1, b: { c: "x", d: true } }, 0));
    print(made(3));
    const outside = new Items<int>();
    outside.add(4).add(5);
    let sum = 0;
    for (const x of outside.values()) sum += x;
    print(sum, outside.pair().count);
    print(local({ n: 1, s: "t" }));
    print(given({ n: 1, s: "t" }));
    print(given({ other: true }));
    print("done.");
}

main();
