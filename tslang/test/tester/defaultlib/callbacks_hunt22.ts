// Hunt 22, the parts every memory model takes (#2310, #2314-#2320, #2327, #2328)
type Ev = { type: "add"; n: number } | { type: "reset" };
const apply = (t: number, e: Ev) => { switch (e.type) { case "add": return t + e.n; case "reset": return 0; } };

const total = async (n: number): Promise<number> => {
    if (n <= 0) return 0;
    const rs = await Promise.all([n - 1].map(total));
    return rs[0] + n;
};
function say(n: number): void { console.log("say", n); }
async function wait(n: number): Promise<void> { console.log("wait", n); }
function callWith<T, V>(x: T, g: (x: T) => V): V { const r: V = g(x); return r; }

interface P { x: number; y: number }
type J = number | J[] | { [k: string]: J };
function kind(j: J) { if (typeof j !== "object") return "n"; return Array.isArray(j) ? "arr" : "dict"; }
class Res { [Symbol.dispose]() { console.log("close"); } }

class A { hi() { return "A"; } }
class B extends A { hi() { return "B"; } }
interface Shape { kind: string; area(): number }
const make: Record<string, (...a: number[]) => Shape> = {
    circle: r => ({ kind: "circle", area: () => 3 * r * r }),
    rect: (w, h) => ({ kind: "rect", area() { return w * h; } })
};
type Sh = { k: "c"; r: number } | { k: "s"; w: number };
const area = (s: Sh) => s.k === "c" ? s.r : s.w;
type Tree<T> = { v: T; l?: Tree<T> };
function top<T>(t: Tree<T>): T { return t.v; }

async function main() {
    const evs: Ev[] = [{ type: "add", n: 2 }, { type: "reset" }, { type: "add", n: 3 }];
    console.log(evs.reduce(apply, 0));
    console.log(await total(3));
    const xs = [1, 2].map(say);
    console.log(xs.length, xs);
    console.log(callWith(5, say));
    await Promise.all([1, 2].map(wait));
    const ps: Promise<void>[] = [];
    for (let i = 0; i < 3; i++) ps.push(wait(i));
    await Promise.all(ps);
    const p = { x: 1, y: 2 };
    const f = (a: P) => a.x;
    console.log(f(p), p);
    console.log(kind([1]), kind({ a: 1 }), kind(1));
    { using a = new Res(); console.log("body"); }
    const reg: Record<string, new () => A> = { a: A, b: B };
    console.log(new reg.b().hi(), new reg["a"]().hi());
    console.log(make.circle(2).area(), make["rect"](2, 3).area());
    const o = { d: 3 };
    (o as { d: number }).d = 1.5;
    console.log(o);
    console.log([{ k: "c" as const, r: 1 }, { k: "s" as const, w: 2 }].map(area));
    console.log(top({ v: 2, l: { v: 1 } }));
    console.log("done.");
}
main();
