// An interface value asserted to a wider interface has the members its object has (#2789)
interface S { k: string }
interface T extends S { w: number; add(n: number): number }
interface U extends T { z: string }
class C implements T { k = "c"; w = 7; add(n: number) { this.w += n; return this.w; } }
class D implements S { k = "d"; }
class E implements U { k = "e"; w = 1; z = "zz"; add(n: number) { return n; } }

function width(s: S): number { return s.k === "d" ? 0 : (s as T).w; }
assert(width(new C()) == 7 && width(new D()) == 0 && width(new E()) == 1);

function text(s: S): string { return (s as U).z; }
assert(text(new E()) == "zz");

function grow(s: S): number { const t = s as T; t.add(2); t.w++; return (s as T).w; }
assert(grow(new C()) == 10);

function orNull(s: S | null): number { const t = s as T | null; return t ? t.w : -1; }
assert(orNull(null) == -1 && orNull(new C()) == 7);

// a tree of object literals, each node seen as its kind
interface Tree { kind: string }
interface Num extends Tree { value: number }
interface Add extends Tree { l: Tree; r: Tree }
function sum(n: Tree): number {
    if (n.kind === "num") return (n as Num).value;
    const a = n as Add;
    return sum(a.l) + sum(a.r);
}
function num(value: number): Num { return { kind: "num", value }; }
function add(l: Tree, r: Tree): Add { return { kind: "add", l, r }; }
function tree() { return sum(add(num(2), add(num(3), num(4)))); }
assert(tree() == 9);

// by a type predicate, and an interface of no relation
function isNum(n: Tree): n is Num { return n.kind === "num"; }
function valueOf(n: Tree) { if (isNum(n)) return n.value; return 0; }
assert(valueOf(num(5)) == 5 && valueOf(add(num(1), num(1))) == 0);
interface A { a: number }
interface B { b: number }
class AB implements A, B { a = 1; b = 2; }
function other(x: A) { return (x as unknown as B).b; }
assert(other(new AB()) == 2);
print("done.");
