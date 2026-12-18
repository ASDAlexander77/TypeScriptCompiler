// #1843: under rc a call through an interface whose methods write nothing (`area` of `Sq` and `Rc`) does not hold
// the object it reads out of an array across the call - a retain and a release around each call took the loop twice
// the time. A generator elsewhere in the program (which writes an element of its state) changes nothing.
interface Shape {
    area(): number;
}

class Sq implements Shape {
    constructor(public s: number) {}
    area(): number {
        return this.s * this.s;
    }
}

class Rc implements Shape {
    constructor(public w: number, public h: number) {}
    area(): number {
        return this.w * this.h;
    }
}

function sum(shapes: Shape[]): number {
    let total: number = 0;
    for (let i = 0; i < shapes.length; i++) total += shapes[i].area();
    return total;
}

function* count(n: number) {
    for (let i = 0; i < n; i++) yield i;
}

function main() {
    const shapes: Shape[] = [];
    for (let i = 0; i < 10; i++) {
        if (i % 2 == 0) shapes.push(new Sq(i));
        else shapes.push(new Rc(i, 2));
    }

    let local: number = 0;
    for (let i = 0; i < shapes.length; i++) local += shapes[i].area();

    let steps: number = 0;
    for (const v of count(3)) steps += v;

    assert(sum(shapes) == 170, "sum");
    assert(local == 170, "local");
    assert(steps == 3, "steps");
    print("done.");
}
