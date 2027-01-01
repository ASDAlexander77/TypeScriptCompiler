// ...those -mm=own refuses: an object literal with arrows that capture, returned as a declared type (#2959)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type O_ow3 = { r: (b: number) => number }; function p_ow3(a: number): O_ow3 { const o: O_ow3 = { r: b => a + b }; return o; } note(p_ow3(2).r(3));
check("ow3", "5|");

type O_ow5 = { r: (b: number) => number }; function p_ow5(a: number) { return { r: (b: number): number => a + b }; } const o_ow5: O_ow5 = p_ow5(2); note(o_ow5.r(3));
check("ow5", "5|");

type O_ow10 = { get: () => number; inc: () => void }; function p_ow10(): O_ow10 { let n = 0; return { get: () => n, inc: () => { n++; } }; } const o_ow10 = p_ow10(); o_ow10.inc(); o_ow10.inc(); note(o_ow10.get());
check("ow10", "2|");

type O_ow11 = { get: () => number; inc: () => void }; function f_ow11() { let n = 0; const o: O_ow11 = { get: () => n, inc: () => { n++; } }; o.inc(); o.inc(); note(o.get(), n); } f_ow11();
check("ow11", "2 2|");

type O_ox8 = { r: (b: number) => number; q: () => number }; function p_ox8(a: number): O_ox8 { let n = a; const r = (b: number) => { n += b; return n; }; const q = () => n; return { r, q }; } const o_ox8 = p_ox8(2); o_ox8.r(3); note(o_ox8.q());
check("ox8", "5|");

print("done.");
