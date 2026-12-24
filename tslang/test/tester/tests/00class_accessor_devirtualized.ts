// A getter or a setter no class overrides is called directly; one that a class overrides - declared before or after the
// use, alone or with its pair, any number of classes down - is found by the object.

class Item {
    constructor(public id: number) {}
}

// nothing extends it
class Plain {
    private _n: number = 0;
    private _s: string = "";
    private _item: Item | null = null;

    get n(): number {
        return this._n;
    }

    set n(v: number) {
        this._n = v;
    }

    get s(): string {
        return this._s;
    }

    set s(v: string) {
        this._s = v;
    }

    get item(): Item | null {
        return this._item;
    }

    set item(v: Item | null) {
        this._item = v;
    }

    // a getter alone, a value it makes
    get text(): string {
        return this._s + "/" + this._n;
    }

    // a setter alone
    set twice(v: number) {
        this.n = v * 2;
    }
}

function addTo(p: Plain, v: number): number {
    p.n = p.n + v;
    return p.n;
}

// each of the pair overridden alone, by a class declared after the code that uses it
class Base {
    protected _a: number = 1;
    protected _b: number = 1;

    get a(): number {
        return this._a;
    }

    set a(v: number) {
        this._a = v;
    }

    get b(): number {
        return this._b;
    }

    set b(v: number) {
        this._b = v;
    }

    get label(): string {
        return "base " + this._a;
    }
}

function useA(o: Base): number {
    o.a = 5;
    o.a += 2;
    return o.a;
}

function useB(o: Base): number {
    o.b = 5;
    o.b++;
    return o.b;
}

function labelOf(o: Base): string {
    return o.label;
}

class OnlyGetter extends Base {
    get a(): number {
        return this._a * 10;
    }

    set a(v: number) {
        super.a = v;
    }
}

class Middle extends Base {}

class Below extends Middle {
    get b(): number {
        return super.b;
    }

    set b(v: number) {
        this._b = v + 100;
    }

    get label(): string {
        return "below " + this._b;
    }
}

abstract class Named {
    abstract get name(): string;

    hello(): string {
        return "hello " + this.name;
    }
}

class Cat extends Named {
    get name(): string {
        return "cat";
    }
}

class Cell<T> {
    constructor(private _v: T) {}

    get v(): T {
        return this._v;
    }

    set v(x: T) {
        this._v = x;
    }
}

class Loud extends Cell<string> {
    get v(): string {
        return super.v + "!";
    }

    set v(x: string) {
        super.v = x;
    }
}

function textOf(c: Cell<string>): string {
    return c.v;
}

function plain() {
    const p = new Plain();
    for (let i = 0; i < 10; i++) {
        p.n = p.n + i;
    }

    assert(p.n == 45, "a pair in a loop");
    p.n -= 5;
    p.n++;
    assert(p.n == 41, "compound");
    assert(addTo(p, 1) == 42, "through a parameter");
    p.twice = 4;
    assert(p.n == 8, "a setter alone");

    for (let i = 0; i < 3; i++) {
        p.s = p.s + "x" + i;
        p.item = new Item(i);
    }

    assert(p.s == "x0x1x2" && p.text == "x0x1x2/8", "texts");
    const item = p.item;
    assert(item != null && item.id == 2, "an object");
    p.item = null;
    assert(p.item == null, "null");
}

function overridden() {
    assert(useA(new Base()) == 7 && useB(new Base()) == 6, "the base's own");
    assert(useA(new OnlyGetter()) == 520, "a getter overridden after its use");
    assert(useB(new OnlyGetter()) == 6, "the pair it leaves alone");
    assert(useB(new Below()) == 206, "a setter overridden two classes down");
    assert(useA(new Below()) == 7, "through the class between");
    assert(labelOf(new Middle()) == "base 1" && labelOf(new Below()) == "below 1", "a getter alone");
}

function others() {
    const n: Named = new Cat();
    assert(n.name == "cat" && n.hello() == "hello cat", "abstract");

    const c = new Cell<number>(1);
    c.v = c.v + 1;
    assert(c.v == 2, "generic");
    assert(textOf(new Cell<string>("a")) == "a" && textOf(new Loud("a")) == "a!", "a specialization overridden");
}

function main() {
    plain();
    overridden();
    others();
    print("done.");
}
