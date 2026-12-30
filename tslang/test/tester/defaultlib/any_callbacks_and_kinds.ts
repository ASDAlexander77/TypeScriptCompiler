// functions given through an `any`, `typeof` and `instanceof` of one, a constructor (#2797, #2799, #2801, #2804)
// (each program as Node runs it: the .expected is its output)

function c_p_c1() {
    class E { each(f: (n: number) => void) { f(1); } } const e: any = new E(); e.each(v => print(v));
}
c_p_c1();

function c_p_c10() {
    function run(cb: any) { return cb(1, "x"); } print(run((a: number, b: string) => a + b), run((a, b) => b), run(() => 5));
}
c_p_c10();

function c_p_c11() {
    let t: any = ["b", "a"]; if (Array.isArray(t)) { t.sort((a, b) => a < b ? -1 : 1); print(t.join()); } let u: any = [{ n: 2 }, { n: 1 }]; if (Array.isArray(u)) { u.sort((a, b) => a.n - b.n); print(u[0].n); }
}
c_p_c11();

function c_p_c12() {
    let t: any = [3, 1]; const s = (t as number[]).sort((a, b) => a - b); print(s.join()); t.sort((a: number, b: number) => a - b); print(t.join());
}
c_p_c12();

function c_p_c2() {
    class E { each(f: (n: number, s: string) => string) { print(f(1, "a")); } } const e: any = new E(); e.each((n, s) => n + s);
}
c_p_c2();

function c_p_c3() {
    class E { each(f: (n: number) => void) { f(1); } } const e: any = new E(); e.each((v: number) => print(v));
}
c_p_c3();

function c_p_c4() {
    class E<T> { constructor(private v: T) {} each(f: (n: T) => void) { f(this.v); } } const e: any = new E("q"); e.each(v => print(v));
}
c_p_c4();

function c_p_c5() {
    const g: any = (f: (n: number) => number) => f(2); print(g(x => x * 3)); print(g((x: number) => x * 4));
}
c_p_c5();

function c_p_c6() {
    const o: any = { run(cb: (s: string) => void) { cb("hey"); } }; o.run(s => print(s.length));
}
c_p_c6();

function c_p_c7() {
    const m = new Map([["a", 1]]); const f: any = (v, k) => print(k, v); m.forEach(f);
}
c_p_c7();

function c_p_c8() {
    const xs = [1, 2]; const f: any = x => x + 1; print(xs.map(f).join()); const h: (n: number) => number = f; print(h(4));
}
c_p_c8();

function c_p_c9() {
    const m: any = new Map([["a", 1]]); m.forEach((v: number, k: string) => print(k, v));
}
c_p_c9();

function e_e1() {
    const o: any = { f(x: number) { return x + 1; }, g: "s" };
    if (typeof o.f === "function") console.log(o.f(1));
    console.log(typeof o.f == "function" ? o.f(2) : 0, typeof o.g === "function" ? o.g() : "none");
    const h: any = (x: number) => x * 2; if (typeof h === "function") console.log(h(4));
}
e_e1();

function e_e2() {
    const a: any = "Hello"; const b = "World"; console.log(a < b, a < "World", "A" < a, a > "A");
}
e_e2();

function r2b_p_i2() {
    class R { *[Symbol.iterator]() { yield 1; yield 2; } } const v: any = new R(); for (const x of v) print(x); print([...v].length);
}
r2b_p_i2();

function r2b_p_i3() {
    let v: any = new Uint8Array([4, 5]); print(v[1], v.length); for (const x of v) print(x);
}
r2b_p_i3();

function r2b_p_i4() {
    let v: any = new Map([["a", 1]]); for (const [k, x] of v) print(k, x); v = new Set([3]); for (const x of v) print(x);
}
r2b_p_i4();

function r2b_p_i5() {
    const v: any = "ab"; print(v[1], v.length); for (const c of v) print(c);
}
r2b_p_i5();

function r2b_p_i6() {
    const ms: any[] = [..."a1b2".matchAll(/([a-z])(\d)/g)]; print(ms.length, ms[0][1], ms[1][2]);
}
r2b_p_i6();

function r2b_p_i7() {
    const o: any = { m: "x1".match(/\d/) }; print(o.m[0], o.m.index); const { m } = o; print(m[0]);
}
r2b_p_i7();

function r2b_p_i8() {
    let m; const lines = ["k: v", "bad", "a: b"]; for (const l of lines) { m = l.match(/^(\w+): (\w+)$/); if (!m) { print("no"); continue; } const [, k, v] = m; print(k, v); }
}
r2b_p_i8();

function r2b_p_j1() {
    let m; for (const s of ["a", "b"]) { m = s; if (m === "a") continue; print(m.toUpperCase(), m.length); }
}
r2b_p_j1();

function r2b_p_j2() {
    let last; for (const n of [1, 2, 3]) { if (last !== undefined && n > last) print(n - last); last = n; }
}
r2b_p_j2();

function r2b_p_j3() {
    let cur; const out = []; for (const w of ["a", "b", "", "c"]) { if (w === "") { out.push(cur); cur = undefined; continue; } cur = cur ? cur + w : w; } out.push(cur); print(out.join("|"));
}
r2b_p_j3();

function r2b_p_j4() {
    let head = null; for (const v of [1, 2, 3]) head = { v, next: head }; let n = 0; for (let c = head; c; c = c.next) n += c.v; print(n);
}
r2b_p_j4();

function r2b_p_j5() {
    let a, b, c; a = b = c = 5; print(a + b + c); let s; s = ""; for (const x of ["p", "q"]) s += x; print(s); let i, j; for (i = 0, j = 10; i < j; i++, j--); print(i, j);
}
r2b_p_j5();

function r2b_p_j6() {
    let res = []; for (let i = 0; i < 3; i++) res.push(i * 2); print(res.join(), res.length); let nu = null; nu = "text"; print(nu.length);
}
r2b_p_j6();

function r2b_p_j9() {
    let ob: any = {}; ob["a"] = 1; ob.b = "x"; ob[3] = true; print(Object.keys(ob).join(), ob.a, ob.b); for (const k in ob) print(k); delete ob.a; print(JSON.stringify(ob));
}
r2b_p_j9();

print("done.");
