// ...those -mm=own refuses: what a callback gives for a [K, V][] parameter is a pair (#2972)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function mapTo_pa7<T, U>(a: T[], f: (x: T, i: number) => U): U[] { const r: U[] = []; let i = 0; for (const x of a) r.push(f(x, i++)); return r; } type T7_pa7 = { id: number; n: string }; const ts7_pa7: T7_pa7[] = [{ id: 1, n: "ab" }, { id: 2, n: "c" }]; class Ix_pa7<K, V> { ks: K[] = []; vs: V[] = []; constructor(values?: readonly (readonly [K, V])[]) { if (values) for (const [k, v] of values) { this.ks.push(k); this.vs.push(v); } } get(k: K) { for (let i = 0; i < this.ks.length; i++) if (this.ks[i] == k) return this.vs[i]; return undefined; } } const ix_pa7 = new Ix_pa7(mapTo_pa7(ts7_pa7, t => [t.id, t])); note(ix_pa7.get(1)!.n.length, ix_pa7.get(2)!.n, ix_pa7.get(5) === undefined);
check("pa7", "2 c true|");

class Ix8_pa8<K, V> { ks: K[] = []; vs: V[] = []; constructor(values: [K, V][]) { for (const [k, v] of values) { this.ks.push(k); this.vs.push(v); } } } const i8_pa8 = new Ix8_pa8([...["x", "yy"].filter(w => w.length > 1).map(w => { const l = w.length; return [w + l, l]; })]); note(i8_pa8.ks[0].length, i8_pa8.vs[0] + 1);
check("pa8", "3 3|");

print("done.");
