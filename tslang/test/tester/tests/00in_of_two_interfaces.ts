// `"b" in v` of an object that is two interfaces of a union: its tag names one of them, and the object is asked for the rest (#2927)

let said = "";
function note(text: string) { said += text + ";"; }

interface A { a(): number } interface B { b(): number }
class C implements A, B { n = 5; a() { return 1; } b() { return this.n; } }
class OnlyA implements A { a() { return 10; } }
class Sub extends OnlyA { b() { return 20; } }
function f(v: A | B) { if ("b" in v) note(`b ${v.b()}`); else note(`a ${v.a()}`); }
f(new C()); f(new OnlyA()); f(new Sub());
const asBase: OnlyA = new Sub(); f(asBase);

interface P { x: number } interface Q { y: number }
const o: P | Q = { x: 1, y: 2 };
note(`${"x" in o} ${"y" in o}`);
if ("y" in o) note(`y ${o.y}`); else note(`x ${o.x}`);
const held = { x: 3, y: 4 };
function g(v: P | Q) { if ("y" in v) { v.y += 10; note(`y ${v.y}`); } else note(`x ${v.x}`); }
g(held); note(`${held.y}`); g({ x: 7 }); g({ y: 8 });

// a type predicate
function isQ(v: P | Q): v is Q { return "y" in v; }
function h(v: P | Q) { if (isQ(v)) note(`Q ${v.y}`); else note(`P ${v.x}`); }
h(held); h({ x: 1 });

// three members: what is left of the union
interface R { z: number }
function k(v: P | Q | R) {
    if ("x" in v) { note(`x ${v.x}`); return; }
    if ("y" in v) note(`y ${v.y}`); else note(`z ${v.z}`);
}
k({ x: 1, y: 2, z: 3 }); k({ y: 2, z: 3 }); k({ z: 3 });
interface Y1 { y: number; one: number } interface Y2 { y: number; two: number }
function two(v: P | Y1 | Y2) {
    if ("y" in v) { note(`y ${v.y}`); if ("two" in v) note(`two ${v.two}`); else note(`one ${v.one}`); } else note(`x ${v.x}`);
}
two({ x: 1, y: 2, two: 3 }); two({ x: 1, y: 2, one: 4 }); two({ x: 1 }); two({ y: 5, two: 6 });

// a key no member names
function other(v: P | Q) { note(`${"w" in v}`); }
const more = { x: 1, w: 2 };
other(more); other(held);
function single(v: P) { note(`${"y" in v} ${"w" in v}`); }
single(held); single(more);

// an optional field
const maybe: { x: number; y?: number } = { x: 1 };
function opt(v: P | Q) { note(`${"y" in v}`); }
opt(held);
for (const v of [new C(), new OnlyA()] as (A | B)[]) f(v);

print(said);
assert(said == "b 5;a 10;b 20;b 20;true true;y 2;y 14;14;x 7;y 18;Q 14;P 1;x 1;y 2;z 3;y 2;two 3;y 2;one 4;x 1;y 5;two 6;true;false;true false;false true;true;b 5;a 10;");
print("done.");
