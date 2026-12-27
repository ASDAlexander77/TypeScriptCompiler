// What a call that throws, or a `finally` / `catch` that throws on, leaves the frame holding is given back once, and not
// before a handler is done with it (#2606, #2608, #2609). Under rc and own the leak checker runs it (sanitize-address), so
// each form is one no exception may lose an object by; the values are the same in every model.
class K { s: string; next: K | null = null; constructor(i: number) { this.s = "k" + i; } }
class Base { s: string; constructor(i: number) { this.s = "b" + i; } }
class Sub extends Base { t: string; constructor(i: number) { super(i); this.t = "t" + i; } }
class Holder { k: K | null = null; all: K[] = []; }
class Bad { s: string; constructor(i: number) { this.s = "b" + i; fails(i, 1); } }
function fails(i: number, at: number) { if (i == at) throw "no"; return "f" + i; }
@noinline function mk(i: number): K { return new K(i); }
@noinline function mkS(i: number): string { return "s" + i; }
@noinline function mkA(i: number): string[] { return ["a" + i, "b"]; }
let seen = 0;
// ---- moved after a call that throws
function reads(k: K) { return k.s.length; }
function usedAfter(i: number) { const k = new K(i); fails(i, 1); return reads(k) + k.s.length; }
function storedBefore(h: Holder, i: number) { const k = new K(i); h.k = k; fails(i, 1); return 1; }
function pushedBefore(h: Holder, i: number) { const k = new K(i); h.all.push(k); fails(i, 1); return 1; }
function oneBranch(h: Holder, i: number, b: boolean) { const k = new K(i); if (b) { h.k = k; } fails(i, 1); return 1; }
function branchThenReturn(i: number, b: boolean): K { const k = new K(i); if (b) { fails(i, 1); return k; } fails(i, 2); return k; }
function caughtInside(i: number): K { const k = new K(i); try { fails(i, 1); } catch (e) { return k; } return k; }
function rethrown(i: number): K { const k = new K(i); try { fails(i, 1); } catch (e) { fails(i, 1); } finally { fails(i, 2); } return k; }
function finallyReads(i: number): K { let n = 0; const k = new K(i); try { fails(i, 1); } finally { n += k.s.length; } return k; }
function loopTwo(i: number) { const all: K[] = []; for (let j = 0; j < 4; j++) { const a = new K(j); const b = new K(j + 10); fails(j, i); all.push(a); fails(j + 1, i); all.push(b); } return all.length; }
function loopContinue(i: number) { const all: K[] = []; for (let j = 0; j < 4; j++) { const a = new K(j); if (j == 1) continue; fails(j, i); all.push(a); if (j == 2) break; } return all.length; }
function badCtor(i: number): Bad { const b = new Bad(i); fails(i, 2); return b; }
function nested(i: number): K { const a = new K(i); const b = new K(i + 1); fails(i, 1); a.next = b; fails(i, 2); return a; }
function captured(i: number) { const k = new K(i); const f = () => k.s.length; fails(i, 1); return f(); }
function letMoved(i: number): K { let k = new K(i); fails(i, 1); const o = k; fails(i, 2); return o; }
function arr(i: number): string[] { const xs = ["x" + i]; fails(i, 1); const ys = xs; fails(i, 2); return ys; }
function s1(i: number): string { const s = "x" + i; fails(i, 1); return s; }
function s2(i: number): K { const k = mk(i); fails(i, 1); return k; }
function s3(i: number): string { const s = mkS(i); fails(i, 1); return s; }
function s4(i: number): string[] { const a = mkA(i); fails(i, 1); return a; }
function s5(i: number): string[] { const a = ["x" + i, "y"]; fails(i, 1); return a; }
function s6(i: number): string[] { const o: string[] = []; const s = "x" + i; fails(i, 1); o.push(s); return o; }
function s7(i: number): K[] { const o: K[] = []; const k = mk(i); fails(i, 1); o.push(k); return o; }
function s8(i: number): string { const s = "x" + i; try { fails(i, 1); } finally { seen += s.length; } return s; }
function s9(i: number): K { const k = mk(i); try { fails(i, 1); } finally { seen += k.s.length; } return k; }
function sa(i: number) { const k = { a: "x" + i, b: [i] }; fails(i, 1); return k; }
function sc(i: number): string { let s = "x" + i; s += "y"; fails(i, 1); return s; }
// ---- locals assigned again
function t1(i: number): string { let s = "x" + i; s += "y"; fails(i, 1); s = s + "z"; fails(i, 2); return s; }
function t3(i: number): K { let k = new K(i); fails(i, 1); k = new K(i + 1); fails(i, 2); return k; }
function t4(i: number, o: K[]): number { let k = new K(i); if (i % 2 == 0) { k = new K(i + 5); fails(i, 2); } fails(i, 1); o.push(k); fails(i, 3); return 1; }
function t5(i: number): string[] { let xs = ["a" + i]; try { fails(i, 1); xs = ["b" + i, "c"]; fails(i, 2); } finally { seen += xs[0].length; } return xs; }
function t6(i: number): K { let k = new K(i); while (true) { try { fails(i, 1); break; } catch (e) { k = new K(i + 7); fails(i, 1); } } return k; }
function t7(i: number): string[] { let xs = ["a" + i]; const ys = ["q" + i]; fails(i, 1); if (i == 2) { fails(i, 2); return ys; } fails(i, 3); return xs; }
function t8(i: number, o: string[][]): string[] { const xs = ["a" + i]; if (i == 3) { o.push(xs); fails(i, 3); return ["n"]; } fails(i, 1); return xs; }
function t9(i: number, o: K[]) { for (let j = 0; j < 3; j++) { let k = new K(j); fails(j, i); if (j == 1) { o.push(k); continue; } fails(j, i - 1); o.push(k); } return o.length; }
// ---- read by a `finally` or a `catch` that throws on
function f1(i: number): K { const k = new K(i); try { fails(i, 1); } finally { seen += k.s.length; fails(i, 2); seen += k.s.length; } return k; }
function f2(h: Holder, i: number) { const k = new K(i); try { fails(i, 1); h.k = k; fails(i, 2); } finally { seen += k.s.length; } return 1; }
function f3(h: Holder, i: number) { const k = new K(i); try { fails(i, 1); } finally { seen += k.s.length; h.all.push(k); } return 1; }
function f4(i: number): K { const k = new K(i); try { try { fails(i, 1); } finally { seen += k.s.length; } fails(i, 2); } finally { seen += k.s.length; } return k; }
function f5(i: number) { const all: K[] = []; for (let j = 0; j < 4; j++) { const k = new K(j); try { fails(j, i); } finally { seen += k.s.length; } all.push(k); } return all.length; }
function f6(i: number): K { let k = new K(i); try { fails(i, 1); } finally { seen += k.s.length; } const o = k; return o; }
function f7(i: number): K { const k = new K(i); try { fails(i, 1); } catch (e) { seen += k.s.length; throw e; } return k; }
function f8(i: number): K { const k = new K(i); try { fails(i, 1); return k; } finally { seen += 1; } }
function q1(i: number): K { const k = new K(i); k.next = new K(i + 10); const n = k.next!; try { fails(i, 1); } finally { seen += n.s.length; } return k; }
function q2(i: number): Sub { const k = new Sub(i); const b: Base = k; try { fails(i, 1); } finally { seen += b.s.length; } return k; }
function q3(i: number) { const all: K[] = []; for (let j = 0; j < 4; j++) { const k = new K(j); const s = k.s; try { fails(j, i); all.push(k); fails(j + 1, i); } finally { seen += s.length; } } return all.length; }
function q4(i: number): K { const k = new K(i); try { fails(i, 1); } catch (e) { try { fails(i, 1); } catch (f) { seen += k.s.length; throw f; } } return k; }
function q5(i: number): K { const k = new K(i); try { try { try { fails(i, 1); } finally { seen += k.s.length; } fails(i, 2); } finally { seen += 1; } fails(i, 3); } finally { seen += k.s.length; } return k; }
function q6(i: number): K { const k = new K(i); try { fails(i, 1); } catch (e) { if (i == 1) throw k; } return k; }
function q7(i: number, h: Holder) { const k = new K(i); try { fails(i, 1); } catch (e) { h.all.push(k); throw e; } return 1; }
function q8(i: number): K { const k = new K(i); for (let j = 0; j < 3; j++) { try { fails(j, i); } catch (e) { seen += k.s.length; if (j == 2) throw e; } } return k; }
function q9(i: number) { const k = new K(i); const f = () => k.s.length; const g = () => f() + 1; try { fails(i, 1); } finally { seen += g(); } return k.s.length; }
function qa(i: number): string { const s = "x" + i; const t = [s, s]; try { fails(i, 1); } finally { seen += t[1].length; } return s; }
function qb(i: number) { let xs = ["x" + i]; try { try { fails(i, 1); } finally { seen += xs[0].length; } xs = ["y" + i, "z"]; fails(i, 2); } finally { seen += xs.length; } return xs.length; }
// ---- reached through a closure, a part of it
function m1(i: number): number { const xs = ["x" + i, "y"]; const f = () => xs[0].length; try { fails(i, 1); } finally { seen += f(); } return f(); }
function m2(i: number): K { const k = new K(i); const f = () => k.s.length; try { fails(i, 1); } finally { seen += f(); } return k; }
function m4(i: number): K { const k = new K(i); const s = k.s; try { fails(i, 1); } finally { seen += s.length; } return k; }
function m5(i: number): string[] { const xs = ["x" + i, "y"]; const z = xs[0]; try { fails(i, 1); } finally { seen += z.length; } const ys = xs; return ys; }
function m6(k: K, all: K[], i: number) { const s = k.s; try { fails(i, 1); } finally { seen += s.length; } all.push(k); return 1; }
// ---- moved on some paths, held on the others
function t2(i: number): string[] { const o: string[] = []; let s = ""; for (let j = 0; j < 4; j++) { s = "a" + j; fails(j, i); o.push(s); fails(j + 1, i); } return o; }
function v1(i: number): string[] { const o: string[] = []; let s = ""; for (let j = 0; j < 4; j++) { s = "a" + j; fails(j, i); o.push(s); fails(j + 1, i); } return o; }
function v2(i: number, o: K[]): number { let k = new K(0); for (let j = 1; j < 4; j++) { fails(j, i); if (j % 2 == 0) { o.push(k); fails(j + 1, i); k = new K(j); } fails(j + 2, i); } return o.length; }
function v3(i: number, o: K[]): number { const k = new K(i); if (i % 2 == 0) { fails(i, 2); o.push(k); fails(i, 4); } else { fails(i, 1); } fails(i, 3); return o.length; }
function v4(i: number, o: string[]): number { let s = "q" + i; try { fails(i, 1); if (i > 3) { o.push(s); fails(i, 4); s = "r" + i; } fails(i, 2); } finally { seen++; } return s.length; }

function run(i: number) {
    const h = new Holder(); const o: K[] = []; const p: string[][] = []; const q: string[] = []; let n = 0;
    try { n += usedAfter(i); } catch (e) { n += 100; }
    try { n += storedBefore(h, i); } catch (e) { n += 100; }
    try { n += pushedBefore(h, i); } catch (e) { n += 100; }
    try { n += oneBranch(h, i, i == 1); } catch (e) { n += 100; }
    try { n += oneBranch(h, i, false); } catch (e) { n += 100; }
    try { n += branchThenReturn(i, true).s.length; } catch (e) { n += 100; }
    try { n += branchThenReturn(i, false).s.length; } catch (e) { n += 100; }
    try { n += caughtInside(i).s.length; } catch (e) { n += 100; }
    try { n += rethrown(i).s.length; } catch (e) { n += 100; }
    try { n += finallyReads(i).s.length; } catch (e) { n += 100; }
    try { n += loopTwo(i); } catch (e) { n += 100; }
    try { n += loopContinue(i); } catch (e) { n += 100; }
    try { n += badCtor(i).s.length; } catch (e) { n += 100; }
    try { n += nested(i).next!.s.length; } catch (e) { n += 100; }
    try { n += captured(i); } catch (e) { n += 100; }
    try { n += letMoved(i).s.length; } catch (e) { n += 100; }
    try { n += arr(i)[0].length; } catch (e) { n += 100; }
    try { n += s1(i).length; } catch (e) { n += 100; }
    try { n += s2(i).s.length; } catch (e) { n += 100; }
    try { n += s3(i).length; } catch (e) { n += 100; }
    try { n += s4(i).length; } catch (e) { n += 100; }
    try { n += s5(i).length; } catch (e) { n += 100; }
    try { n += s6(i).length; } catch (e) { n += 100; }
    try { n += s7(i).length; } catch (e) { n += 100; }
    try { n += s8(i).length; } catch (e) { n += 100; }
    try { n += s9(i).s.length; } catch (e) { n += 100; }
    try { n += sa(i).a.length; } catch (e) { n += 100; }
    try { n += sc(i).length; } catch (e) { n += 100; }
    try { n += t1(i).length; } catch (e) { n += 100; }
    try { n += t3(i).s.length; } catch (e) { n += 100; }
    try { n += t4(i, o); } catch (e) { n += 100; }
    try { n += t5(i).length; } catch (e) { n += 100; }
    try { n += t6(i).s.length; } catch (e) { n += 100; }
    try { n += t7(i).length; } catch (e) { n += 100; }
    try { n += t8(i, p).length; } catch (e) { n += 100; }
    try { n += t9(i, o); } catch (e) { n += 100; }
    try { n += f1(i).s.length; } catch (e) { n += 100; }
    try { n += f2(h, i); } catch (e) { n += 100; }
    try { n += f3(h, i); } catch (e) { n += 100; }
    try { n += f4(i).s.length; } catch (e) { n += 100; }
    try { n += f5(i); } catch (e) { n += 100; }
    try { n += f6(i).s.length; } catch (e) { n += 100; }
    try { n += f7(i).s.length; } catch (e) { n += 100; }
    try { n += f8(i).s.length; } catch (e) { n += 100; }
    try { n += q1(i).s.length; } catch (e) { n += 100; }
    try { n += q2(i).t.length; } catch (e) { n += 100; }
    try { n += q3(i); } catch (e) { n += 100; }
    try { n += q4(i).s.length; } catch (e) { n += 100; }
    try { n += q5(i).s.length; } catch (e) { n += 100; }
    try { n += q6(i).s.length; } catch (e) { n += 100; }
    try { n += q7(i, h); } catch (e) { n += 100; }
    try { n += q8(i).s.length; } catch (e) { n += 100; }
    try { n += q9(i); } catch (e) { n += 100; }
    try { n += qa(i).length; } catch (e) { n += 100; }
    try { n += qb(i); } catch (e) { n += 100; }
    try { n += m1(i); } catch (e) { n += 100; }
    try { n += m2(i).s.length; } catch (e) { n += 100; }
    try { n += m4(i).s.length; } catch (e) { n += 100; }
    try { n += m5(i).length; } catch (e) { n += 100; }
    try { n += m6(new K(i), o, i); } catch (e) { n += 100; }
    try { n += t2(i).length; } catch (e) { n += 100; }
    try { n += v1(i).length; } catch (e) { n += 100; }
    try { n += v2(i, o); } catch (e) { n += 100; }
    try { n += v3(i, o); } catch (e) { n += 100; }
    try { n += v4(i, q); } catch (e) { n += 100; }
    return n + q.length + h.all.length + o.length + p.length + (h.k ? h.k!.s.length : 0);
}

const want = [819, 6113, 2776, 1310, 824, 251, 159];
const wantSeen = [57, 119, 180, 245, 312, 379, 446];
function main() {
    for (let i = 0; i < want.length; i++) {
        const got = run(i);
        assert(got == want[i], "values " + i + ": " + got);
        assert(seen == wantSeen[i], "seen " + i + ": " + seen);
    }

    print("done.");
}

main();
