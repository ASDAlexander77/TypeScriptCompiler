// `a.filter(f).map(g).reduce(h, first)` is one loop where the functions only read (#2558): no array is made for
// what the filter keeps or the map gives. The values are those of the three library calls.
class Item {
    name: string;
    price: number;
    count: number;
    active: boolean;
    constructor(name: string, price: number, count: number, active: boolean) {
        this.name = name;
        this.price = price;
        this.count = count;
        this.active = active;
    }
}

class Basket {
    items: Item[] = [];
    rate = 1.5;
    total(): number {
        return this.items.filter(i => i.active).map(i => i.price * i.count * this.rate).reduce((s, v) => s + v, 0);
    }
}

export function positiveDoubled(a: number[]): number {
    return a.filter(x => x > 0).map(x => x * 2).reduce((p, q) => p + q, 0);
}

function sumOf<T>(a: T[], weight: number): number {
    return a.map(x => <number>x * weight).filter(x => x > 1).reduce((s, x) => s + x, 0);
}

let calls = 0;
function counted(x: number): number { calls++; return x; }

function main() {
    const a: number[] = [];
    for (let i = 0; i < 100; i++) a.push(((i * 7) % 13) * 0.25 - 1);

    // the chain, against the three steps taken one at a time
    const kept = a.filter(x => x > 0);
    const doubled = kept.map(x => x * 2);
    let want: number = 0;
    for (const v of doubled) want += v;
    assert(positiveDoubled(a) == want, "filter map reduce");
    assert(positiveDoubled([]) == 0 && positiveDoubled([-1, -2]) == 0 && positiveDoubled([3]) == 6, "short ones");

    // a map alone, a filter alone, several of each
    assert(a.map(x => x * x).reduce((s, x) => s + x, 0) == a.reduce((s, x) => s + x * x, 0), "map reduce");
    assert([1, 2, 3, 4, 5, 6].filter(x => x % 2 == 0).reduce((s, x) => s + x, 100) == 112, "filter reduce");
    assert([1, 2, 3, 4, 5, 6, 7, 8].filter(x => x > 2).map(x => x * 3).filter(x => x % 2 == 0).map(x => x + 1).reduce((s, x) => s + x, 0) == 13 + 19 + 25, "four in front");

    // the first value's type is the result's: a number, an int, a boolean
    const ints = [5, 7, 9];
    assert(ints.map(x => x / 2).reduce((s, x) => s + x, 0) == 10.5, "a number");
    assert(ints.filter(x => x > 5).reduce((s, x) => s * x, 1) == 63, "a product");
    assert(ints.map(x => x > 6).reduce((all, x) => all && x, true) == false, "a boolean");
    assert(ints.map(x => x > 4).reduce((all, x) => all && x, true) == true, "a boolean, true");
    assert(ints.map(x => x * 0.5).reduce((m, x) => Math.max(m, x), -1) == 4.5, "Math");
    assert(ints.map(x => x * 0.5).reduce((m, x) => x > m ? x : m, 0) == 4.5, "a conditional");

    // objects and strings
    const basket = new Basket();
    basket.items.push(new Item("a", 2, 3, true));
    basket.items.push(new Item("b", 100, 1, false));
    basket.items.push(new Item("c", 0.5, 4, true));
    assert(basket.total() == 12, "objects, this");
    assert(basket.items.filter(i => i.name != "a").map(i => i.name.length + i.count).reduce((s, n) => s + n, 0) == 7, "strings of objects");
    assert(["x", "yy", "zzz"].map(s => s.length).filter(n => n > 1).reduce((s, n) => s + n, 0) == 5, "strings");
    assert(["x", "yy", "zzz"].map(s => s + "!").filter(s => s.length > 2).reduce((s, t) => s + t.length, 0) == 7, "strings made");

    // names: the same parameter name in each, a name from outside that a function in front also uses
    const n = 10;
    assert([1, 2, 3].filter(n => n > 1).map(v => v * n).reduce((s, v) => s + v, 0) == 50, "a name from outside");
    assert([1, 2, 3].filter(x => x > 1).map(x => x * n).reduce((x, y) => x + y, 0) == 50, "the same name");
    const s = 1000;
    assert([1, 2, 3].map(v => v + s).reduce((s, v) => s + v, 0) == 3006, "the result's name outside");

    // in a generic function, in a closure, in a loop, twice in an expression
    assert(sumOf<number>([1, 2, 3], 0.5) == 1.5, "generic");
    const scaled = (k: number) => [1, 2, 3].map(x => x * k).filter(x => x > k).reduce((s, x) => s + x, 0);
    assert(scaled(2) == 10 && scaled(-1) == 0, "closure");
    let total: number = 0;
    for (let r = 0; r < 5; r++) total += [1, 2, 3, 4].filter(x => x > r).map(x => x - r).reduce((s, x) => s + x, 0);
    assert(total == 10 + 6 + 3 + 1, "in a loop");
    assert([1, 2].map(x => x + 1).reduce((s, x) => s + x, 0) * [3, 4].filter(x => x > 3).reduce((s, x) => s + x, 0) == 20, "two in one");

    // not one loop, the same values: a function that does something, a typed array, an index, a block
    calls = 0;
    assert([1, 2, 3].filter(x => counted(x) > 1).map(x => x * 2).reduce((s, x) => s + x, 0) == 10 && calls == 3, "a call");
    let seen = "";
    assert([1, 2, 3].filter(x => x > 1).map(x => { seen += x; return x; }).reduce((s, x) => s + x, 0) == 5 && seen == "23", "a block");
    assert(new Int32Array([1, 2, 3]).map(x => x * 1.5).reduce((s, x) => s + x, 0) == 8, "a typed array keeps ints");
    assert([5, 6, 7].map((x, i) => x * i).reduce((s, x) => s + x, 0) == 20, "an index");
    assert([5, 6, 7].map(x => x + 1).reduce((s, x, i) => s + x * i, 0) == 7 + 16, "an index in the reduce");
    assert([5, 6, 7].map(x => x + 1).reduce((s, x) => s + x) == 21, "no first value");

    print("done.");
}
