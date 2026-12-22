// Hunt 22, everyday programs (#2309-#2328)

// an async function that throws, its promise waited for later (#2309)
async function bad(): Promise<number> { throw new Error("bad"); }
async function good(n: number): Promise<string> { return "g" + n; }
class Job { n = 4; async run(x: number) { if (x > 1) throw new Error("m" + this.n); return x; } }
async function rejectedLater() {
    const p = bad();
    console.log("after");
    try { await p; } catch (e) { console.log("caught", (e as Error).message); }
    const q = bad();
    const r = await q.catch(e => 5);
    const g = good(3);
    try { console.log(r, await g); } catch (e) { console.log("no"); }
    const j = new Job().run(2);
    try { await j; } catch (e) { console.log(e instanceof Error, (e as Error).message); }
}

// a function that gives back in every case of its switch (#2310)
type Ev = { type: "add"; n: number } | { type: "reset" };
const apply = (t: number, e: Ev) => { switch (e.type) { case "add": return t + e.n; case "reset": return 0; } };

// JSON given a type with arrays and objects in it (#2311)
interface Data { users: { name: string }[]; total: number; ns: number[][] }
interface Info { o: { name: string; tags: string[]; in: { a: number }[] } }

// two constants of the file that read each other in their functions (#2313)
interface State { next(): State; name: string }
const first: State = { name: "a", next: () => second };
const second: State = { name: "b", next: () => first };

// an async function given as a callback, and one that calls itself so (#2317)
const total = async (n: number): Promise<number> => {
    if (n <= 0) return 0;
    const rs = await Promise.all([n - 1].map(total));
    return rs[0] + n;
};
function say(n: number): void { console.log("say", n); }
async function wait(n: number): Promise<void> { console.log("wait", n); }
function callWith<T, V>(x: T, g: (x: T) => V): V { const r: V = g(x); return r; }
function listOf<T, V>(x: T, g: (x: T) => V): V[] { const r: V[] = []; r.push(g(x)); return r; }
async function arraysOfNothing() {
    const xs = [1, 2].map(say);
    console.log(xs.length, xs);
    for (const x of xs) console.log(x);
    console.log([say(3), say(4)]);
    console.log(callWith(5, say), listOf(6, say));
    await Promise.all([1, 2].map(wait));
    const ps: Promise<void>[] = [];
    for (let i = 0; i < 3; i++) ps.push(wait(i));
    await Promise.all(ps);
    console.log(ps.length);
}

// an object read by a key of its type, printed after (#2318)
interface P { x: number; y: number }

// `typeof` and Array.isArray of a recursive type (#2319)
type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
const size = (j: Json): number => j === null || typeof j !== "object" ? 1 : Array.isArray(j) ? 10 : 100;

// `using` in a block (#2320)
class Res { [Symbol.dispose]() { console.log("close"); } }

function copy(o: any): any { const r: any = {}; for (const k in o) r[k] = o[k]; return r; }

// interfaces that name each other (#2323)
interface Plugin { name: string; init?: (c: Ctx) => void }
interface Ctx { log: string[] }
const run = (ps: Plugin[]) => { const c: Ctx = { log: [] }; ps.forEach(p => p.init?.(c)); return c.log; };

function* two(): Generator<number, void, unknown> { yield 1; yield 2; }

async function main() {
    await rejectedLater();
    const evs: Ev[] = [{ type: "add", n: 2 }, { type: "reset" }, { type: "add", n: 3 }];
    console.log(evs.reduce(apply, 0));
    const data = JSON.parse('{"users":[{"name":"Ann"}],"total":2,"ns":[[1],[2,3]]}') as Data;
    console.log(data.total, data.users.length, data.users[0].name, data.ns[1][1]);
    const info = JSON.parse('{"o":{"name":"Ann","tags":["x"],"in":[{"a":1}]}}') as Info;
    console.log(info.o.name, info.o.tags[0], info.o.in[0].a);
    console.log(first.next().name, first.next().next().name);
    console.log(await total(3));
    await arraysOfNothing();
    const p = { x: 1, y: 2 };
    const f = (a: P) => a.x;
    console.log(f(p), p);
    console.log(size({ a: 1 }), size([1]), size("s"));
    { using a = new Res(); console.log("body"); }
    const r: any = {};
    for (const k of ["a", "b"]) r[k] = k + 1;
    console.log(r, copy({ a: 1, b: "x" }));
    console.log(run([{ name: "a", init: c => c.log.push("a") }]));
    const g = two();
    g.next();
    console.log(g.return().done, g.next().done);
    console.log("done.");
}
main();
