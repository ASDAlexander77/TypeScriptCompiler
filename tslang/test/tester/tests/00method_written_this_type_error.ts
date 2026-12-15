// A call on an instance of a method whose written `this:` the instance's class does not convert to is refused, as
// tsc's TS2684 (USER RULING on #1469): the body reads `this` as an Example the Weird is not.

class Example {
    v = 7;
    getNumber(): number { return this.v; }
}

class Weird {
    doSomething(this: Example) {
        return this.getNumber();
    }
}

function main() {
    const w = new Weird();
    print(w.doSomething());
}