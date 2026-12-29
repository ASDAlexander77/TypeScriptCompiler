// `with` at the top level of a file, of a variable, a class's object and one inside another (#2701)
class P { x = 3; add(n: number) { return this.x + n; } }
const p = new P();
const o = { q: 1 };
let total = 0;
with (o) with (p) total += q + x + add(1);
with (o) { q = 5; }
assert(total == 8);
assert(o.q == 5);
with (new P()) { total = x; }
assert(total == 3);
print("done.");
