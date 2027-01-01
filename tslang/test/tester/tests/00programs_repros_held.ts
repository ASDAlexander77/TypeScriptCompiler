// ...those -mm=own refuses: programs that were run against Node, each cut to what went wrong (#2989-#3019, #3021, #3022)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class C_r04<T> { private v: T | undefined; remember(make: () => T): T { if (this.v === undefined) this.v = make(); return this.v; } }
interface S_r04 { user: string; hits: number } const c_r04 = new C_r04<S_r04>();
let built_r04 = 0; const build_r04 = () => ({ user: "d", hits: ++built_r04 });
c_r04.remember(build_r04).hits += 10; note(c_r04.remember(build_r04).hits, built_r04);
check("repfix04", "11 1|");

interface B_r18 { t: string } const u_r18: unknown[] = [{ t: "x" }]; const b_r18 = u_r18 as B_r18[]; note(b_r18[0].t);
check("repfix18", "x|");

interface J_r58 { name: string; after: string[] } const js_r58: J_r58[] = [{ name: "a", after: [] }]; function f_r58(l: J_r58[]) { return l.length; }
const more_r58 = [...js_r58, { name: "z", after: ["z"] }]; note(f_r58(more_r58));
check("repfix58", "2|");

class E1_rv2a { hs: ((v: number) => void)[] = []; on(h: (v: number) => void): () => void { this.hs.push(h); return () => { this.hs = []; }; } once(h: (v: number) => void) { const off = this.on((p) => { off(); h(p); }); } }
const e_rv2a = new E1_rv2a(); e_rv2a.once((v) => note("got", v)); for (const h of e_rv2a.hs) h(5); note(e_rv2a.hs.length);
check("repfixv2a", "got 5|0|");

function on_rv2b<K extends string>(k: K, h: (v: number) => void): () => void { h(1); return () => { note("off"); }; } let n_rv2b = 0; const go_rv2b = () => { const off = on_rv2b("a", (p) => { n_rv2b++; if (n_rv2b > 1) off(); }); return off; }; go_rv2b()();
check("repfixv2b", "off|");

interface Sc_rv39c<T> { parse(i: unknown): T | undefined } const str_rv39c: Sc_rv39c<string> = { parse(i) { if (typeof i === "string") return i; return undefined; } }; const u_rv39c: Sc_rv39c<unknown> = str_rv39c; note(u_rv39c.parse("me"), u_rv39c.parse(1));
check("repfixv39c", "me undefined|");

print("done.");
