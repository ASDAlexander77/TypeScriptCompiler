// A method no virtual call names leaves its class's vtable (#1339): an object kept in an array keeps the vtable,
// which named every method, so every method of the class - and all it calls - stayed linked.
// unread-virtual-slots-ir.cmake checks the optimized IR of this file: Thing.unusedA and Thing.unusedB are gone,
// and the methods the calls below reach through a vtable, an interface or a bound method still run.

class Thing {
    n: number;
    constructor(n: number) {
        this.n = n;
    }
    used(): number {
        return this.n + 1;
    }
    unusedA(): number {
        return this.n * 1000;
    }
    unusedB(): number {
        return this.n * 2000;
    }
}

// an override called only through the base's slot
class Shape {
    area(): number {
        return 0;
    }
    name(): string {
        return "shape";
    }
}

class Square extends Shape {
    side = 3;
    area(): number {
        return this.side * this.side;
    }
}

// a method called only through an interface
interface Named {
    label(): string;
}

class Tag implements Named {
    label(): string {
        return "tag";
    }
    other(): string {
        return "other";
    }
}

// a slot of another arity than the one it overrides
class Base2 {
    get(): number {
        return 1;
    }
}

class Derived2 extends Base2 {
    get(scale?: number): number {
        return scale === undefined ? 2 : 2 * scale;
    }
}

// a method only taken as a value
class Holder {
    k = 7;
    value(): number {
        return this.k;
    }
}

// a static called through the class as a value
class Maker {
    static make(): number {
        return 5;
    }
}

class SubMaker extends Maker {
    static make(): number {
        return 6;
    }
}

// accessors
class Box {
    private v: number = 4;
    get size(): number {
        return this.v;
    }
    set size(value: number) {
        this.v = value;
    }
}

// #1451: a method of the same name as another class's, called only on the other one's receiver
class Motion {
    n = 2;
    spin(): number {
        return this.n;
    }
}

class FastMotion extends Motion {
    spin(): number {
        return this.n * 10;
    }
}

class Wheel {
    n = 3;
    spin(): number {
        return this.n * 100;
    }
    roll(): number {
        return this.n;
    }
}

// ...and a class held as Motion though it does not extend it (its members are Motion's): its slot stays
class Rotor {
    n = 4;
    spin(): number {
        return this.n * 1000;
    }
}

// an inherited method called on the subclass's receiver
class Animal {
    legs(): number {
        return 4;
    }
    sound(): string {
        return "...";
    }
}

class Dog extends Animal {
    sound(): string {
        return "woof";
    }
}

// accessors no one reads or writes leave; one read through an interface, or overridden and read through the base,
// stays
class Gadget {
    private v = 5;
    get facet(): number {
        return this.v * 7;
    }
    set facet(value: number) {
        this.v = value;
    }
    get size(): number {
        return this.v;
    }
}

interface Glowing {
    glow: number;
}

class Lamp implements Glowing {
    get glow(): number {
        return 11;
    }
}

class Level {
    get level(): number {
        return 1;
    }
}

class DeepLevel extends Level {
    get level(): number {
        return 2;
    }
}

// a class value passed as a parameter of another class type: the call names the parameter class's static
function callFunc(x = class { static prop: number; static func(): number; }) {
    return x.func();
}

const things: Thing[] = [];
const shapes: Shape[] = [];
const holders: Holder[] = [];

function main() {
    things.push(new Thing(41));
    assert(things[0].used() == 42);

    shapes.push(new Square());
    assert(shapes[0].area() == 9, "override through the base slot");

    const named: Named = new Tag();
    assert(named.label() == "tag", "through an interface");

    const b: Base2 = new Derived2();
    assert(b.get() == 2, "arity thunk slot");
    const d = new Derived2();
    assert(d.get(3) == 6);

    holders.push(new Holder());
    const f = holders[0].value;
    assert(f() == 7, "bound method");

    const cls: typeof Maker = SubMaker;
    assert(cls.make() == 6, "static through the class value");

    const boxes: Box[] = [new Box()];
    boxes[0].size = 8;
    assert(boxes[0].size == 8, "accessor");

    assert(callFunc(class { static prop = 9; static func(): number { return this.prop; } }) == 9, "a class value of another class type");

    const motions: Motion[] = [new Motion(), new FastMotion()];
    const wheels: Wheel[] = [new Wheel()];
    assert(motions[0].spin() == 2 && motions[1].spin() == 20, "Motion's spin");
    assert(wheels[0].roll() == 3, "Wheel's spin is called by nothing");

    const rotor: Motion = new Rotor();
    motions.push(rotor);
    assert(motions[2].spin() == 4000, "a class held as another it does not extend");

    const dogs: Dog[] = [new Dog()];
    assert(dogs[0].legs() == 4 && dogs[0].sound() == "woof", "an inherited method on the subclass's receiver");

    const gadgets: Gadget[] = [new Gadget()];
    assert(gadgets[0].size == 5, "a getter read");

    const glowing: Glowing = new Lamp();
    assert(glowing.glow == 11, "a getter read through an interface");

    const levels: Level[] = [new Level(), new DeepLevel()];
    assert(levels[0].level == 1 && levels[1].level == 2, "an overridden getter through the base");

    print("done.");
}
