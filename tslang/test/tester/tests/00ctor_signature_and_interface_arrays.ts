// #1795: a class with constructor overloads given for `{ new (): T }` is made by its constructor of no parameters (it
// was the first declared, called with its argument missing), and T is the class (it was any).
// #1786: an array literal of objects given as an array of an interface: each element is given as the interface, over
// the same object; an integer field the interface expects as `number` is a number.
class Person {
    constructor(public name: string) {}

    constructor() {
        this.name = "John Doe";
    }
}

class Factory {
    public static createInstance<T>(type: { new (): T }): T {
        return new type();
    }
}

interface Line {
    name: string;
    unit: number;
    qty: number;
}

function sum(lines: Line[]) {
    return lines.reduce((s, l) => s + l.unit * l.qty, 0);
}

function halve(lines: Line[]) {
    for (const l of lines) l.qty = l.qty / 2;
}

function main() {
    const a = Factory.createInstance(Person);
    assert(a.name == "John Doe", "the constructor of no parameters");
    assert(new Person("x").name == "x" && new Person().name == "John Doe", "new picks by its arguments");

    const lines = [{ name: "a", unit: 12.5, qty: 2 }, { name: "b", unit: 3, qty: 1 }];
    assert(sum(lines) == 28, "integer and fractional fields");

    const one = [{ name: "c", unit: 1.5, qty: 4 }];
    assert(sum(one) == 6, "one element");
    assert(sum([{ name: "d", unit: 2, qty: 3 }]) == 6, "a literal given");

    halve(lines);
    assert(lines[0].qty == 1 && lines[1].qty == 0.5, "written through the interface: the same objects");

    print("done.");
}
