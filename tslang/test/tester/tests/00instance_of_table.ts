// `x instanceof C` is told by the object's class table first (#2449), and an instance of a generic class that extends
// another is one of the generic (#2460).
class Shape { n = 1; }
class Square extends Shape { side = 2; }
class Round extends Shape { r = 3; }
class SmallSquare extends Square { }
class Tiny extends SmallSquare { }
class Other { n = 1; }
class Base { a = 1; }
class Sub<T> extends Base { v: T; constructor(v: T) { super(); this.v = v; } }
class SubSub<T> extends Sub<T> { }
class Plain<T> { v: T; constructor(v: T) { this.v = v; } }
// a family of more classes than are told by their tables
class F { k = 0; } class F1 extends F { } class F2 extends F { } class F3 extends F { } class F4 extends F { }
class F5 extends F4 { } class F6 extends F5 { } class F7 extends F6 { } class F8 extends F7 { } class F9 extends F8 { } class F10 extends F9 { }

function squares(all: Shape[]): int { let n = 0; for (let i = 0; i < all.length; i++) if (all[i] instanceof Square) n++; return n; }
function smalls(all: Shape[]): int { let n = 0; for (const s of all) if (s instanceof SmallSquare) n++; return n; }
function shapes(all: Shape[]): int { let n = 0; for (const s of all) if (s instanceof Shape) n++; return n; }
function side(s: Shape): int { return s instanceof Square ? s.side : s instanceof Round ? s.r : 0; }
function fours(all: F[]): int { let n = 0; for (const f of all) if (f instanceof F4) n++; return n; }
function thirds(all: F[]): int { let n = 0; for (const f of all) if (f instanceof F3) n++; return n; }
function isSquare(x: any): boolean { return x instanceof Square; }

function main() {
    const all: Shape[] = [new Shape(), new Square(), new Round(), new SmallSquare(), new Tiny(), new Round()];
    assert(squares(all) == 3 && smalls(all) == 2 && shapes(all) == 6);
    assert(side(all[0]) == 0 && side(all[1]) == 2 && side(all[2]) == 3 && side(all[4]) == 2);
    const family: F[] = [new F(), new F1(), new F2(), new F3(), new F4(), new F5(), new F6(), new F7(), new F8(), new F9(), new F10()];
    assert(fours(family) == 7 && thirds(family) == 1);
    assert(isSquare(new Tiny()) && !isSquare(new Round()) && !isSquare(new Other()) && !isSquare("Square") && !isSquare(1));

    const s: Base = new Sub<number>(1);
    assert(s instanceof Sub && s instanceof Base && !(s instanceof SubSub));
    const t: Base = new SubSub<string>("a");
    assert(t instanceof Sub && t instanceof SubSub && t instanceof Base);
    const b = new Base();
    assert(!(b instanceof Sub) && b instanceof Base);
    const p: any = new Plain<number>(1);
    assert(p instanceof Plain && !(p instanceof Base));

    let caught = 0;
    try { for (const x of all) if (x instanceof Round) throw new Round(); } catch (e: any) { if (e instanceof Round) caught = 1; }
    assert(caught == 1);
    print("done.");
}

main();
