// A class method's written `this: T` naming another type than its class is what its body sees `this` as (USER
// RULING on #1469): a base class or an interface the class implements casts the receiver at entry; an unrelated class
// compiles (tsc's inferParameterWithMethodCallInitializer.ts) - a call on an instance of it is refused, as TS2684.

class Example {
    v = 7;
    getNumber(): number { return this.v; }
}

class Weird {
    doSomething(this: Example, a: number = this.getNumber()) {
        return this.getNumber() + a;
    }
}

interface Named { name(): string; }

class Base {
    tag = "base";
    describe(this: Base): string { return "I am " + this.tag; }
}

class Derived extends Base implements Named {
    name(): string { return "derived"; }
    greet(this: Named, punct: string = "!") { return "hello " + this.name() + punct; }
    viaBase(this: Base) { return this.tag + "!"; }
}

function main() {
    const d = new Derived();
    print(d.greet());
    print(d.greet("?"));
    print(d.viaBase());
    print(d.describe());
    print("done.");
}
