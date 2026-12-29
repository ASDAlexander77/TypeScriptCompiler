// A switch on a number compares as `===` does (#2704): the number was made an integer, so 2.5 was equal to `case 2`, and NaN,
// Infinity and undefined to `case 0`
function few(x: number): string { switch (x) { case 2: return "two"; case 0: return "zero"; case -1: return "m1"; default: return "d"; } }
// (this many whole cases are a jump table)
function many(x: number): string {
    switch (x) { case 0: return "a"; case 1: return "b"; case 2: return "c"; case 3: return "d"; case 4: return "e"; case -2: return "f"; default: return "-"; }
}
const nan = 0 / 0, inf = 1 / 0;
let zero = 0, one = 1;
assert(few(2) == "two" && few(2.5) == "d" && few(0) == "zero" && few(-0) == "zero" && few(-1) == "m1" && few(-0.5) == "d");
assert(few(nan) == "d" && few(inf) == "d" && few(-inf) == "d" && few(1e300) == "d" && few(4294967298) == "d");
assert(many(0) == "a" && many(-0) == "a" && many(1) == "b" && many(2) == "c" && many(3) == "d" && many(4) == "e" && many(-2) == "f");
assert(many(0.5) == "-" && many(3.999) == "-" && many(-1) == "-" && many(5) == "-" && many(-2.5) == "-" && many(4.5) == "-");
assert(many(nan) == "-" && many(inf) == "-" && many(-inf) == "-" && many(1e300) == "-" && many(4294967298) == "-" && many(-1e19) == "-");

// whole cases, others and variables among each other, and a default that is not the last
function mixed(x: number): string {
    let r = "";
    switch (x) { case 1: r += "1"; case 1.5: r += "1.5"; break; default: r += "d"; case 2: r += "2"; case 3: r += "3"; break; case 4: r += "4"; case one / 4: r += "q"; }
    return r;
}
assert(mixed(1) == "11.5" && mixed(1.5) == "1.5" && mixed(2) == "23" && mixed(3) == "3" && mixed(4) == "4q" && mixed(0.25) == "q");
assert(mixed(2.5) == "d23" && mixed(nan) == "d23");

// the greatest and the least of an integer
function edges(x: number): number { switch (x) { case 2147483647: return 1; case -2147483648: return 2; case 0: return 3; case 7: return 4; default: return 0; } }
assert(edges(2147483647) == 1 && edges(-2147483648) == 2 && edges(0) == 3 && edges(7) == 4 && edges(2147483648) == 0 && edges(1) == 0 && edges(nan) == 0);

function maybe(x?: number): string { switch (x) { case 0: return "0"; case 2: return "2"; case undefined: return "u"; default: return "d"; } }
assert(maybe() == "u" && maybe(0) == "0" && maybe(2) == "2" && maybe(2.5) == "d");
function maybeNot(x?: number): string { switch (x) { case 0: return "0"; case 1: return "1"; case 2: return "2"; case 3: return "3"; default: return "d"; } }
assert(maybeNot() == "d" && maybeNot(0) == "0" && maybeNot(3) == "3" && maybeNot(3.5) == "d");
function boxed(x: any): string { switch (x) { case 0: return "0"; case 2: return "2"; case "2": return "s2"; case true: return "t"; default: return "d"; } }
assert(boxed(0) == "0" && boxed(2) == "2" && boxed("2") == "s2" && boxed(2.5) == "d" && boxed(true) == "t" && boxed(undefined) == "d" && boxed(1) == "d");
function unknown(x: unknown): string { switch (x) { case 0: return "0"; case 2: return "2"; default: return "d"; } }
assert(unknown(0) == "0" && unknown(2) == "2" && unknown(2.5) == "d" && unknown("2") == "d");

enum E { A, B = 5 }
function member(x: number): string { switch (x) { case E.A: return "A"; case E.B: return "B"; default: return "d"; } }
assert(member(0) == "A" && member(5) == "B" && member(5.5) == "d" && member(0.2) == "d");
function ofEnum(x: E): string { switch (x) { case E.A: return "A"; case E.B: return "B"; } }
assert(ofEnum(E.A) == "A" && ofEnum(E.B) == "B");

let big = 4294967298, seen = "";
switch (big) { case 2: seen = "2"; break; case 4294967298: seen = "big"; break; }
assert(seen == "big");
switch (one % zero) { case 0: seen = "0"; break; default: seen = "NaN"; }
assert(seen == "NaN");
let i = 2;
switch (i) { case 2.5: seen = "2.5"; break; case 2: seen = "2"; break; }
assert(seen == "2");
print("done.");
