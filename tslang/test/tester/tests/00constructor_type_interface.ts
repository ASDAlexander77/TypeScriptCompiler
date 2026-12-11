// a class given for a constructor type whose result is an interface (`new (s: number) => Shape`), and `new c(s)`
// of one (#1195)
interface Shape {
    area(): number;
}

class Sq implements Shape {
    constructor(public s: number) {}
    area() { return this.s * this.s; }
}

namespace Geo {
    export class Circ implements Shape {
        constructor(public r: number) {}
        area() { return 3 * this.r * this.r; }
    }
}

class Fixed implements Shape {
    area() { return 7; }
}

class Scaled implements Shape {
    constructor(public s: number, public k = 2) {}
    area() { return this.s * this.k; }
}

interface Counted {
    count(): number;
}

class Parts implements Counted {
    n: number;
    constructor(...parts: string[]) { this.n = parts.length; }
    count() { return this.n; }
}

function make(c: new (s: number) => Shape, s: number): Shape {
    return new c(s);
}

function build(c: new (...args: string[]) => Counted): Counted {
    return new c("x", "y", "z");
}

function main() {
    assert(make(Sq, 3).area() == 9, "a class given for the type");
    assert(make(Geo.Circ, 2).area() == 12, "a class of a namespace");
    assert(make(Fixed, 3).area() == 7, "a class without a constructor of its own");
    assert(make(Scaled, 3).area() == 6, "a constructor with an optional parameter");
    assert(build(Parts).count() == 3, "a rest parameter");

    const d: new (n: number) => Shape = Sq;
    let e: new (n: number) => Shape = Geo.Circ;
    assert(new d(2).area() + new e(2).area() == 16, "variables of the type");
    e = Sq;
    assert(new e(3).area() == 9, "reassigned");

    let total = 0;
    for (let i = 0; i < 1000; i++) {
        total += make(Sq, i % 3).area();
    }
    assert(total == 1665, "made in a loop");

    print("done.");
}
