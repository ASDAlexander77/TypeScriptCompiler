// an interface value cast to another interface by way of `any` or `unknown` is the object it holds seen as that one (#2928); an object
// that lacks a member the program reads, or has it as another type, is a TypeError (#2929)

let said = "";
function note(text: string) { said += text + ";"; }

interface A { a: number } interface D { b: number } interface M { m(): number } interface O { a: number; o?: number }
const whole = { a: 1, b: 2, c: 3 };
function viaAny(v: A): D { return v as any as D; }
function store(v: A) { const list: any[] = [v]; return list[0] as D; }
function un(v: A) { const u: unknown = v; return (u as D).b; }
note(`${viaAny(whole).b} ${store(whole).b} ${un(whole)}`);
const back = (whole as A) as any as A; note(`${back.a}`);
viaAny(whole).b = 20; note(`${whole.b}`);
const withM = { a: 5, m() { return this.a * 2; } }; function asM(v: A) { return (v as any as M).m(); } note(`${asM(withM)}`);
function asO(v: A) { const o = v as any as O; return o.o === undefined; } note(`${asO(whole)} ${asO({ a: 1, o: 3 } as O)}`);
const nothing: A | null = null; note(`${(nothing as any as D | null) === null}`);
class C implements A, D { a = 1.5; b = 2.5; } note(`${viaAny(new C()).b}`);
const str: { a: number; b: string } = { a: 1, b: "s" };
try { note(`${viaAny(str).b}`); } catch (e) { note(`refused`); }
try { note(`${viaAny({ a: 1 }).b}`); } catch (e) { note(`refused`); }
function direct(v: A) { return v as unknown as D; }
try { note(`${direct({ a: 9 }).b}`); } catch (e) { note(`refused`); }

// the cast itself (#2929)
interface B2 { b: number; c: number }
function asB2(v: A) { const w = v as B2; return w.b + w.c; }
const part = { a: 1, b: 2 };
let message = "";
try { asB2(part); } catch (e) { message = "refused"; }
assert(message == "refused");
assert(asB2(whole) == 23);

// while nothing in the program reads the member an object lacks, the object is seen as the interface: its other members are read
interface Long { extra: number; b: number; length2: number }
interface Longer extends Long { more: number; twice(): number }
function bOf(v: A) { return (v as Long).b; }
function bOfAny(v: A) { return (v as any as Longer).b; }
assert(bOf(part) == 2);
assert(bOfAny(part) == 2);
assert(bOf({ a: 1, b: 3, length2: 5 } as A) == 3);

print(said);
assert(said == "2 2 2;1;20;10;true false;true;2.5;refused;refused;refused;");
print("done.");
