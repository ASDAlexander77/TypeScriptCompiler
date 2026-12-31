// #2839: a function that declares something of its own and reads a static of a class declared below it, or asks `instanceof`
// of one: what it declares was generated twice ("redefinition of symbol")

let calls = 0;

function side() {
    calls++;
    return calls;
}

function statics() {
    function own() { return 1; }
    const o = { f() { return 2; } };
    class In { k: int = 3; }

    assert(own() + o.f() + new In().k + Later.v == 13, "a number");
    Later.v = 3;
    Later.v++;
    Later.v += own();
    assert(Later.v == 5, "written");
    Later.s += "b";
    Later.s = Later.s + "c";
    assert(Later.s == "abc", "a string");
    Later.a.push(own());
    assert(Later.a.length == 3 && Later.a[2] == 1, "an array");
    Later.a = [own()];
    assert(Later.a.length == 1, "a new array");
    Later.o.x = 4;
    assert(Later.o.x == 4 && Later.o.y == "t", "an object");
    assert(Later.none == null, "null");
    Later.none = new Later();
    assert(Later.none!.n == 1, "an instance");
    assert(Later.made == 11, "a static block's");
    assert(Later.p == 6, "an accessor");
    Later.p = 8;
    assert(Later.p == 8, "written by it");
    assert(Derived.v == 5, "the base's");
    assert(Space.Inner.v == 9, "a namespace's");
}

function instances() {
    class Holder { ask(a: any) { return a instanceof Later ? 1 : 0; } }
    class User { h: Holder | null = null; }

    const l: any = new Later();
    const n: any = 1;
    assert(new User().h == null && new Holder().ask(l) == 1 && new Holder().ask(n) == 0, "asked in a method");
    assert(l instanceof Later && !(n instanceof Later), "asked in the function");
    const d: any = new Derived();
    assert(d instanceof Later && d instanceof Derived && !(l instanceof Derived), "a derived class");
    const base: Later = new Derived();
    assert(base instanceof Derived, "a class's value");
}

function captures() {
    const x = side();
    class C { m() { return x + Other.v; } }
    const D = class { m() { return x; } };
    assert(new C().m() + new D().m() == 22, "locals held by a class");
    assert(calls == 1, "called once");
}

function blocks() {
    let sum = 0;
    for (let i = 0; i < 3; i++) {
        class U { n: int = i; }
        sum += new U().n + Other.v;
    }

    assert(sum == 63, "in a loop");

    class A { static s: int = 2; static { A.s = 5; } }
    interface I { n: int; }
    class B extends A implements I { n: int = 1; }
    const b: I = new B();
    assert(A.s + b.n + Other.v == 26, "statics and an interface of its own");
}

class Later {
    static v: int = 7;
    static s: string = "a";
    static a: int[] = [5, 6];
    static o = { x: 1, y: "t" };
    static none: Later | null = null;
    static made: int;
    private static q: int = 6;
    static { Later.made = 11; }
    static get p() { return Later.q; }
    static set p(value: int) { Later.q = value; }
    n: int = 1;
}

class Derived extends Later { }

class Other { static v: int = 20; }

namespace Space {
    export class Inner { static v: int = 9; }
}

function main() {
    statics();
    instances();
    captures();
    blocks();
    print("done.");
}
