// Functions no `return` is missing from, whose end the compiler could take for reachable (#2700)
type K = "a" | "b";
enum Color { Red, Green }
function fail(message: string): never { throw message; }
class F { fail(): never { throw "f"; } value(x: number): number { if (x) return 1; this.fail(); } }
function covered(k: K): number { switch (k) { case "a": return 1; case "b": return 2; } }
function colors(c: Color): number { switch (c) { case Color.Red: return 1; case Color.Green: return 2; } }
function flag(b: boolean): number { switch (b) { case true: return 1; case false: return 2; } }
function byType(v: string | number): number { switch (typeof v) { case "string": return 1; case "number": return 2; } }
class Held { kind: K = "b"; value(): number { switch (this.kind) { case "a": return 1; case "b": return 2; } } }
function first<T>(k: K, x: T, y: T): T { switch (k) { case "a": return x; case "b": return y; } }
function breaks(x: number): number { switch (x) { case 1: return 1; break; default: return 2; break; } }
function never(x: number): number { if (x) return 1; fail("m"); }
function loops(x: number): number { while (true) { if (x++ > 5) return x; } }
function inner(x: number): number { while (true) { for (;;) { if (x++ > 5) break; } b: for (;;) { if (x++ > 9) break b; } if (x > 9) return x; } }
function outer(x: number): number { a: while (true) { for (const y of [1, 2]) { if (x++ > 5) return y; continue a; } } }
function does(x: number): number { do { return x; } while (x > 0); }
function always(x: number): number { do { if (x++ > 3) return x; } while (true); }
function tried(x: number): number { try { return x; } catch (e) { return 2; } finally { x = 3; } }
function thrown(x: number): number { try { x = x + 1; } finally { throw "t"; } }
function block(x: number): number { { { return x; } } }
function either(x: number): number { if (x > 0) { return 1; } else if (x < 0) { return -1; } else { return 0; } }
function undefinedToo(x: number): number | undefined { if (x > 0) return 1; }
function anything(x: number): any { if (x > 0) return 1; }
function nothing(x: number): void { if (x > 0) return; }
function un(x: number): unknown { if (x > 0) return 1; }
function isText(v: unknown): asserts v is string { if (typeof v != "string") throw "not text"; }
function holds(v: any): asserts v { if (!v) throw "not true"; }
class Checks { check(v: unknown): asserts v is number { if (typeof v != "number") throw "not a number"; } }
function* counts(x: number) { yield x; }
function typed(x: true | false): number { switch (x) { case true: return 1; case false: return 2; } }
assert(covered("b") == 2 && colors(Color.Green) == 2 && breaks(1) == 1 && never(1) == 1 && loops(1) == 7);
assert(inner(1) == 11 && outer(9) == 1 && does(4) == 4 && always(1) == 5 && tried(6) == 6 && block(2) == 2);
assert(either(-4) == -1 && undefinedToo(-1) === undefined && new F().value(1) == 1 && typed(false) == 2);
assert(flag(false) == 2 && byType(4) == 2 && byType("a") == 1 && new Held().value() == 2 && first("b", 3, 4) == 4);
let caught = 0;
try { thrown(1); } catch (e) { caught++; }
try { never(0); } catch (e) { caught++; }
assert(caught == 2);
nothing(1); anything(1); un(1); isText("a"); holds(1); const checks: Checks = new Checks(); checks.check(1);
for (const c of counts(3)) assert(c == 3);
print("done.");
