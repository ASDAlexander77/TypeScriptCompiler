// GitHub #1144 (Asteroids port), items 4, 5 and 6, without the default library: a container of its own stands in
// for the library's Map.

class Registry<V> {
    names: string[] = [];
    values: V[] = [];

    set(name: string, value: V): void {
        this.names.push(name);
        this.values.push(value);
    }

    get(name: string): V | undefined {
        for (let i = 0; i < this.names.length; i++) {
            if (this.names[i] == name) {
                return this.values[i];
            }
        }

        return undefined;
    }

    // item 5: a generator yielding V, of a class value: its last result `{ value: undefined, done: true }` was
    // refused, and the generator with it (a Map of classes: "Class member 'iterValue' can't be found")
    *items() {
        for (let i = 0; i < this.values.length; i++) {
            const value = this.values[i];
            yield value;
        }
    }

    all() {
        return this.items();
    }
}

// item 6: a module-level variable whose type names a class declared further down - the function type's result was
// left unresolved in the instance made for it ("can't assign '(p0: number) => Base' to '(p0: number) =>
// <unresolved>'"); also through a type alias
type Factory = (a: number) => Base;
const factories = new Registry<(a: number) => Base>();
const aliased = new Registry<Factory>();

// item 4: a module-level arrow holding another arrow given to an array method (`a.some(...)`): the adapter made for
// the inner arrow in a dry run named a function no module had ("'ts.Call' op ... does not reference a valid
// function")
const anyAbove2 = (a: number[]): boolean => a.some((k) => k > 2);
const allBelow5 = (a: number[]) => a.every((k) => k < 5);

class Base {
    a: number;
    constructor(a: number) {
        this.a = a;
    }
    hello(): string {
        return "base " + this.a;
    }
}

class D1 extends Base {
    hello(): string {
        return "d1 " + this.a;
    }
}

type BC = new (a: number) => Base;
const classes = new Registry<BC>();

function main() {
    assert(anyAbove2([1, 3]), "some: 3 > 2");
    assert(!anyAbove2([1]), "some: none above 2");
    assert(allBelow5([1, 4]) && !allBelow5([1, 7]), "every");

    factories.set("b", (a: number): Base => new Base(a));
    factories.set("d", (a: number): Base => new D1(a));
    const make = factories.get("d");
    assert(make !== undefined && make(7).hello() == "d1 7", "a factory made a D1");
    aliased.set("m", (a: number): Base => new D1(a));
    const viaAlias = aliased.get("m");
    assert(viaAlias !== undefined && viaAlias(8).hello() == "d1 8", "a factory through an alias");

    classes.set("D1", D1);
    classes.set("Base", Base);
    const c = classes.get("D1");
    assert(c !== undefined && new c(1).hello() == "d1 1", "a class from the registry");

    let names = "";
    for (const v of classes.all()) {
        names += new v(2).hello() + ";";
    }
    assert(names == "d1 2;base 2;", "a generator of classes");

    print("done.");
}
