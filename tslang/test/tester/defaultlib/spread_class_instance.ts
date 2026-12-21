// { ...instance } of a class (#2051): its own fields, a private one too, as JavaScript spreads them - not the compiler's
// hidden vtable field, nor a getter (on the prototype). A private field crashed the compiler; the vtable copy made
// JSON.stringify fail ("Can't resolve property 'length' of type Opaque").
class P { constructor(public x: number, private y: number) {} get sum() { return this.x + this.y; } }
class Named { constructor(public name: string, protected tag: string) {} }
class Sub extends Named { constructor(name: string, public n: number) { super(name, "t"); } }

function main() {
    const o = { ...new P(1, 2) };
    assert(JSON.stringify(o) == "{\"x\":1,\"y\":2}", "private field copied, no vtable");
    assert(o.x == 1, "public field");
    const p = new P(3, 4);
    const q = { ...p, z: 5 };
    assert(q.x == 3 && q.z == 5 && p.sum == 7, "with another field");
    const s = { ...new Sub("a" + q.x, 6) };
    assert(JSON.stringify(s) == "{\"name\":\"a3\",\"tag\":\"t\",\"n\":6}", "subclass, protected base field");
    print("done.");
}
