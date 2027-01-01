// the fields an object is then read by: a literal's own integers, arrays, records, functions, an accessor (#2927)

let said = "";
function note(text: string) { said += text + ";"; }

interface P { x: number } interface Q { y: number } interface T { t: string; u?: number }
function u(v: P | Q) { if ("y" in v) note(`y ${v.y}`); else note(`x ${v.x}`); }
u({ x: 1, y: 2 });
const w = { x: 1, y: 3, m() { return this.y; } }; u(w);
function s(v: P | T) { if ("t" in v) note(`t ${v.t} ${v.u === undefined}`); else note(`x ${v.x}`); }
s({ x: 1, t: "tt" }); s({ x: 1, t: "tt", u: 4 });
interface L { list: number[] } function l(v: P | L) { if ("list" in v) { v.list.push(9); note(`list ${v.list.length} ${v.list[v.list.length - 1]}`); } else note(`x ${v.x}`); }
l({ x: 1, list: [1, 2] }); const keep: { x: number; list: number[] } = { x: 1, list: [5] }; l(keep); note(`${keep.list.length}`);
interface N1 { inner: { n: number } } function n1(v: P | N1) { if ("inner" in v) note(`inner ${v.inner.n}`); else note(`x ${v.x}`); }
n1({ x: 1, inner: { n: 6 } }); const k2: { x: number; inner: { n: number } } = { x: 1, inner: { n: 7 } }; n1(k2);
interface F1 { run(a: number): number } function fn(v: P | F1) { if ("run" in v) note(`run ${v.run(2)}`); else note(`x ${v.x}`); }
fn({ x: 1, run(a: number) { return a * 2; } }); fn({ x: 1, run: (a: number) => a * 3 });
class G<T> implements P { x = 1; constructor(public value: T) {} } interface V { value: number }
function gg(v: P | V) { if ("value" in v) note(`value ${v.value}`); else note(`x ${v.x}`); }
gg(new G<number>(5));
class Acc { x: number = 1; get y(): number { return 11; } } u(new Acc());
const neither = { q: 1, x: 2 }; u(neither);

print(said);
assert(said == "y 2;y 3;t tt true;t tt false;list 3 9;list 2 9;2;inner 6;inner 7;run 4;run 6;value 5;y 11;x 2;");
print("done.");
