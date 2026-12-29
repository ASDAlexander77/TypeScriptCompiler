// #2656: a static field whose initializer calls what is declared after it - a static method of the class, a function,
// another class - stayed 0 (a string, an object: null), and the call did not run. Whether the class needs a static
// constructor was asked before its static fields were made, which are what says so.
let ran = "";

class Number_ {
    static value: number = Number_.make();
    static make() { ran += "n"; return 1; }
}

class This_ {
    static value: number = this.make();
    static make() { return 2; }
}

class Heap {
    x = 3;
    static text: string = Heap.join("a");
    static object: Heap = Heap.create();
    static list: number[] = Heap.numbers(3);
    static maybe: string | undefined = Heap.join("c");
    static join(p: string) { return p + "b"; }
    static create() { return new Heap(); }
    static numbers(n: number) {
        const r: number[] = [];
        for (let i = 0; i < n; i++) {
            r.push(i);
        }

        return r;
    }
}

class Private_ {
    static #value: number = Private_.#make();
    static #make() { return 4; }
    static get() { return Private_.#value; }
}

class Instance {
    static value: number = new Instance().get();
    get() { return 5; }
}

class CallsFunction {
    static value: number = later();
    static generic: number = CallsFunction.same<number>(7);
    static same<T>(v: T): T { return v; }
}

function later() { return 6; }

class CallsClass {
    static value: number = LaterClass.make();
}

class LaterClass {
    static make() { return 8; }
}

class Box<T> {
    static made: number = Box.make();
    v: T;
    constructor(v: T) { this.v = v; }
    static make() { ran += "g"; return 9; }
}

class Accessor {
    static accessor value: number = Accessor.make();
    static make() { return 10; }
}

class Block {
    static value: number = Block.make();
    static twice: number;
    static { Block.twice = Block.value * 2; }
    static make() { return 11; }
}

namespace Inner {
    export class C {
        static value: number = C.make();
        static make() { return 12; }
    }
}

function local() {
    class C {
        static value: number = C.make();
        static make() { return 13; }
    }

    return C.value;
}

function main() {
    assert(Number_.value == 1, "a static method declared later");
    assert(This_.value == 2, "this.make()");
    assert(Heap.text == "ab", "a string");
    assert(Heap.object.x == 3, "an object");
    assert(Heap.list.length == 3 && Heap.list[2] == 2, "an array");
    assert(Heap.maybe == "cb", "string | undefined");
    assert(Private_.get() == 4, "private names");
    assert(Instance.value == 5, "a method of a new instance");
    assert(CallsFunction.value == 6, "a function declared later");
    assert(CallsFunction.generic == 7, "a generic static method");
    assert(CallsClass.value == 8, "a class declared later");
    const a = new Box<number>(1);
    const b = new Box<string>("x");
    assert(Box.made == 9 && a.v == 1 && b.v == "x", "a generic class");
    assert(Accessor.value == 10, "an accessor");
    assert(Block.value == 11 && Block.twice == 22, "a static block reads it");
    assert(Inner.C.value == 12, "in a namespace");
    assert(local() == 13, "in a function");
    assert(ran == "ng", "each call runs once: " + ran);
    print("done.");
}
