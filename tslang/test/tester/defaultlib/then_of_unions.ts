// `.then` of a promise of a union: its callback takes the union, not its first member (#2136, #2150). Compared with
// then_of_unions.expected
async function f(b: boolean) { if (b) return 1.5; return "s"; }
type R = { ok: true; n: number } | { ok: false; e: string };
async function g(n: number): Promise<R> { return n > 0 ? { ok: true, n } : { ok: false, e: "bad" }; }

async function main() {
    await f(false).then(x => { console.log(x); });
    await f(true).then(x => { console.log(x); });
    await g(1).then(r => { console.log(r.ok ? r.n : r.e); });
    await g(0).then(r => { console.log(r.ok ? r.n : r.e); });
    print("done.");
}
