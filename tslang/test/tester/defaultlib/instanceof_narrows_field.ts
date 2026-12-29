// `instanceof` narrows a field and an element as it does a variable (#2691)
class A { x = "ax"; hello() { return "A"; } }
class C extends A { z = "z"; hello() { return "C"; } only() { return "only"; } }
class B { y = 2; }
class G<T> { v: T; constructor(v: T) { this.v = v; } }
class O {
    q: A = new C(); u: A | B | string = new B(); n: C | null = new C(); any: any = new C(); g: G<number> | string = new G<number>(4);
    list: (A | B)[] = [new B(), new C()]; t: [A | B, number] = [new C(), 1];
    f(): string { if (this.q instanceof C) { return this.q.z + this.q.only() + this.q.x; } return "-"; }
}
const o = new O();
console.log(o.f());
console.log(o.q instanceof C ? o.q.z : "-");
if (o.u instanceof B) { console.log(o.u.y); } else if (o.u instanceof A) { console.log(o.u.x); } else { console.log(o.u.length); }
o.u = "text";
if (o.u instanceof B) { console.log(o.u.y); } else if (o.u instanceof A) { console.log(o.u.x); } else { console.log(o.u.length); }
if (o.n instanceof C) { console.log(o.n.z); o.n = null; }
console.log(o.n === null);
if (!(o.q instanceof C)) { console.log("no"); } else { console.log(o.q.only()); }
if (o.any instanceof C) { console.log(o.any.z); }
if (o.t[0] instanceof C) { console.log(o.t[0].z); }
if (o.g instanceof G) { console.log(o.g.v); }
if (o.q instanceof C && o.q.z === "z") { o.q = new A(); console.log(o.q instanceof C, o.q.hello()); }
function name(e: { cause: Error }) { return e.cause instanceof TypeError ? "type " + e.cause.message : "other"; }
console.log(name({ cause: new TypeError("m") }), name({ cause: new Error("m") }));
console.log("done.");
