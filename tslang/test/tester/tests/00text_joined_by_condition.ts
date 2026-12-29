// a text joined with a condition is made longer in place, and is the same text (#2708): globals, fields, variables that closures
// capture, `string | null` ones, aliases that keep the shorter text, calls between
function put(n: string, v: string, expected: string) { if (v !== expected) print(n, v, expected); assert(v === expected, n); }
const w = ["a", "", "bc", "d", "ef"];
let g = "", h = "", side = "";
function look(x: string) { side += "[" + g + "]"; return x; }
class P { t = ""; n: string | null = null; static z = "";
  add(x: string) { this.t = (this.t ? this.t + "," : "") + x; return this; }
  both(o: P, x: string) { this.t = this.t + x; o.t = this.t.length > 3 ? o.t + "|" + x : o.t + x; }
  nul(x: string | null) { this.n = x === null ? null : this.n + "," + x; } }
function f1() { let s = ""; const kept: string[] = []; for (const x of w) { s = (s ? s + "," : "") + x; kept.push(s); } let all = ""; for (const k of kept) all = all ? all + "/" + k : k; return all + "!" + s; }
function f2() { let s = "q", o = ""; for (const x of w) { o = s; s = x ? s + x : s + "-" + o; } return s + "~" + o; }
function f3() { let s = ""; for (const x of w) { s += (s ? "," : "") + x; if (s.length > 4) s = s.length > 6 ? "cut" : s + "+"; } return s; }
function f4() { let s = ""; for (let i = 0; i < 6; i++) s = i % 2 === 0 ? s + i : `${s}<${i}>`; return s; }
function f5() { let s = ""; for (const x of w) s = s.length > 0 ? `${s},${x}` : x; return s; }
function f6() { g = "G"; side = ""; for (const x of w) g = (g ? g + "," : "") + look(x); return g + side; }
function f7() { h = ""; const seen: string[] = []; for (const x of w) { h = h + "," + x; seen.push(h); } let all = ""; for (const k of seen) all += (all ? ";" : "") + k; return h + all; }
function f8() { const p = new P(), o = new P(); for (const x of w) { p.add(x).add("z"); p.both(o, x); } p.both(p, "same"); return p.t + "#" + o.t; }
function f9() { const p = new P(); p.nul("a"); p.nul("b"); const r = p.n; p.nul(null); return r + "" + p.n; }
function f10(): string { let s: string | null = null; const out: string[] = []; for (const x of w) { s = s ? s + "," + x : x; out.push(s); } const l: number = s === null ? 0 : s.length; return s + out.length + l; }
function f11() { let s = ""; let n = 0; for (const x of w) { s = (n ? s + "," : "") + n + x + (n > 2 ? "!" : "?"); n++; } return s; }
function f12() { return w.reduce((s, x) => (s ? s + "," : "") + x, "") + w.reduce((s, x) => s.length > 0 ? `${s};${x}` : x, ""); }
function f13() { let s = ""; w.forEach(x => { s = (s ? s + "," : "") + x; }); const c = () => s; s = s ? s + "." : s; return c(); }
function f14() { for (const x of w) P.z = P.z ? P.z + "/" + x : x; return P.z; }
function f15() { let s = "ab"; s = s ? s + s : s; s = s === "abab" ? s + "," + s.length + s : "no"; let u = s; u = u ? u + "u" : u; return s + u; }
function f16() { let s = ""; try { for (const x of w) { s = s ? s + x : x; if (x === "d") { s = s + "e"; throw s; } } } catch (e) { s = s ? s + "caught" + (e as string) : ""; } finally { s = s ? s + "fin" : "x"; } return s; }
function f17(s: string) { const old = s; s = s ? s + "x" : "y"; s = s ? s + "z" : "y"; return old + s + (old ? old + "," : "") + 5 + 6; }
function* gen() { let s = ""; for (const x of w) { s = (s ? s + "," : "") + x; yield s; } }
function f18() { let r = ""; for (const x of gen()) r = r ? r + "|" + x : x; return r; }
function f19() { let a = "", b = ""; for (const x of w) { a = b ? a + x : x; b = a ? b + a : a; } return a + "=" + b; }
function f20() { let s = "1"; let n = 2; const v = (n > 1 ? s + n : n) + 3 + 4; const z = (n > 1 ? n + n : s + n) + n; return v + ";" + z; }
put("f1", f1(), "a/a,/a,,bc/a,,bc,d/a,,bc,d,ef!a,,bc,d,ef");
put("f2", f2(), "qa-qabcdef~qa-qabcd");
put("f3", f3(), "cut,ef+");
put("f4", f4(), "0<1>2<3>4<5>");
put("f5", f5(), "a,,bc,d,ef");
put("f6", f6(), "G,a,,bc,d,ef[G][G,a][G,a,][G,a,,bc][G,a,,bc,d]");
put("f7", f7(), ",a,,bc,d,ef,a;,a,;,a,,bc;,a,,bc,d;,a,,bc,d,ef");
put("f8", f8(), "a,za,,z,bc,zbc,d,zd,ef,zefsame|same#|a||bc|d|ef");
put("f9", f9(), "null,a,bnull");
put("f10", f10(), "a,,bc,d,ef510");
put("f11", f11(), "0a?,1?,2bc?,3d!,4ef!");
put("f12", f12(), "a,,bc,d,efa;;bc;d;ef");
put("f13", f13(), "a,,bc,d,ef.");
put("f14", f14(), "a//bc/d/ef");
put("f15", f15(), "abab,4abababab,4ababu");
put("f16", f16(), "abcdecaughtabcdefin");
put("f18", f18(), "a|a,|a,,bc|a,,bc,d|a,,bc,d,ef");
put("f19", f19(), "abcdef=aaabcabcdabcdef");
put("f20", f20(), "1234;6");
put("f17", f17("k") + f17(""), "kkxzk,56yz56");
let top = ""; for (const x of w) top = (top ? top + "," : "") + x;
put("top", top, "a,,bc,d,ef");
if (top) top = top ? top + "!" : top;
put("top 2", top, "a,,bc,d,ef!");
// (200,000 pieces each: minutes where each step copies the text)
let many = "";
function long() {
    let a = "", b = "", c = "";
    const p = new P();
    many = "";
    for (let i = 0; i < 200000; i++) {
        a += (a ? "," : "") + "ab";
        b = b ? b + "," + "ab" : "ab";
        if (c) c += ",";
        c = c + "ab";
        many = (many ? many + "," : "") + "ab";
        p.t = p.t ? `${p.t},ab` : "ab";
    }
    return a.length + b.length + c.length + many.length + p.t.length;
}
assert(long() === 5 * 599999, "long");
print("done.");
