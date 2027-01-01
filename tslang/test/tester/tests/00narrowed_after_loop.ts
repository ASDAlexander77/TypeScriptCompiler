// a loop with no `break` out of it ends when its condition is false: what follows it is narrowed by that (#2932)

class P { a = 1; } class Q { b = 2; }
interface A { a: number } interface B { b: number } interface KX { kind: "x"; x: number } interface KY { kind: "y"; y: number }
function isB(v: A | B): v is B { return "b" in v; }

let failed = "";
function check(name: string, first: number, second: number, expected: string) {
    if (`${first} ${second}` != expected) failed += `${name}: ${first} ${second}, not ${expected}; `;
}

function f1(v: string | number): number { for (; typeof v != "string"; ) { v = "s" + v; } return v.length; }
check("typeof_var_for", f1("abc"), f1(12), "3 3");
function f2(v: string | number): number { let n = 0; do { if (n++ > 0) v = "s" + v; } while (typeof v != "string"); return v.length; }
check("typeof_var_do", f2("abc"), f2(12), "3 3");
function f3(v: string | number): number { while (typeof v != "string") { return -5; } return v.length; }
check("typeof_var_ret", f3("abc"), f3(12), "3 -5");
function f4(v: string | number): number { let n = 0; while (typeof v != "string" && n < 9) { v = "s" + v; n++; } return n; }
check("typeof_var_cnt", f4("abc"), f4(12), "0 1");
function f5(v: string | number): number { let n = 0; for (let i = 0; i < 2; i++) { while (typeof v != "string") { v = "s" + v; } n += v.length; v = "abc"; } return n; }
check("typeof_var_twice", f5("abc"), f5(12), "6 6");
function f6(v: string | number): number { out: while (typeof v != "string") { for (;;) { v = "s" + v; continue out; } } return v.length; }
check("typeof_var_lab", f6("abc"), f6(12), "3 3");
function f7(h: { v: string | number }): number { while (typeof h.v != "string") { h.v = "s" + h.v; } return h.v.length; }
check("typeof_field_while", f7({ v: "abc" }), f7({ v: 12 }), "3 3");
function f8(h: { v: string | number }): number { for (let i = 0; typeof h.v != "string"; i++) { h.v = "s" + h.v; } return h.v.length; }
check("typeof_field_forinc", f8({ v: "abc" }), f8({ v: 12 }), "3 3");
function f9(h: { v: string | number }): number { let n = 0; while (typeof h.v != "string") { n++; if (n < 3) continue; h.v = "s" + h.v; } return h.v.length + n; }
check("typeof_field_cont", f9({ v: "abc" }), f9({ v: 12 }), "3 6");
function f10(h: { v: string | number }): number { while (typeof h.v != "string") { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = "s" + h.v; } return h.v.length; }
check("typeof_field_inner", f10({ v: "abc" }), f10({ v: 12 }), "3 3");
function f11(h: { v: string | number }): number { while (typeof h.v != "string") { h.v = "s" + h.v; } const r = h.v.length; h.v = "abc"; return r; }
check("typeof_field_after", f11({ v: "abc" }), f11({ v: 12 }), "3 3");
function f12(h: { v: string | number }): number { while (typeof h.v != "string") h.v = "s" + h.v; return h.v.length; }
check("typeof_field_nobrace", f12({ v: "abc" }), f12({ v: 12 }), "3 3");
function f13(v: string | number): number { while (typeof v == "string") { v = 5; } return v + 1; }
check("typeofnum_var_while", f13("abc"), f13(12), "6 13");
function f14(v: string | number): number { for (let i = 0; typeof v == "string"; i++) { v = 5; } return v + 1; }
check("typeofnum_var_forinc", f14("abc"), f14(12), "6 13");
function f15(v: string | number): number { let n = 0; while (typeof v == "string") { n++; if (n < 3) continue; v = 5; } return v + 1 + n; }
check("typeofnum_var_cont", f15("abc"), f15(12), "9 13");
function f16(v: string | number): number { while (typeof v == "string") { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = 5; } return v + 1; }
check("typeofnum_var_inner", f16("abc"), f16(12), "6 13");
function f17(v: string | number): number { while (typeof v == "string") { v = 5; } const r = v + 1; v = "abc"; return r; }
check("typeofnum_var_after", f17("abc"), f17(12), "6 13");
function f18(v: string | number): number { while (typeof v == "string") v = 5; return v + 1; }
check("typeofnum_var_nobrace", f18("abc"), f18(12), "6 13");
function f19(h: { v: string | number }): number { for (; typeof h.v == "string"; ) { h.v = 5; } return h.v + 1; }
check("typeofnum_field_for", f19({ v: "abc" }), f19({ v: 12 }), "6 13");
function f20(h: { v: string | number }): number { let n = 0; do { if (n++ > 0) h.v = 5; } while (typeof h.v == "string"); return h.v + 1; }
check("typeofnum_field_do", f20({ v: "abc" }), f20({ v: 12 }), "6 13");
function f21(h: { v: string | number }): number { while (typeof h.v == "string") { return -5; } return h.v + 1; }
check("typeofnum_field_ret", f21({ v: "abc" }), f21({ v: 12 }), "-5 13");
function f22(h: { v: string | number }): number { let n = 0; while (typeof h.v == "string" && n < 9) { h.v = 5; n++; } return n; }
check("typeofnum_field_cnt", f22({ v: "abc" }), f22({ v: 12 }), "1 0");
function f23(h: { v: string | number }): number { let n = 0; for (let i = 0; i < 2; i++) { while (typeof h.v == "string") { h.v = 5; } n += h.v + 1; h.v = "abc"; } return n; }
check("typeofnum_field_twice", f23({ v: "abc" }), f23({ v: 12 }), "12 19");
function f24(h: { v: string | number }): number { out: while (typeof h.v == "string") { for (;;) { h.v = 5; continue out; } } return h.v + 1; }
check("typeofnum_field_lab", f24({ v: "abc" }), f24({ v: 12 }), "6 13");
function f25(v: string | null): number { while (v == null) { v = "xy"; } return v.length; }
check("null_var_while", f25("abc"), f25(null), "3 2");
function f26(v: string | null): number { for (let i = 0; v == null; i++) { v = "xy"; } return v.length; }
check("null_var_forinc", f26("abc"), f26(null), "3 2");
function f27(v: string | null): number { let n = 0; while (v == null) { n++; if (n < 3) continue; v = "xy"; } return v.length + n; }
check("null_var_cont", f27("abc"), f27(null), "3 5");
function f28(v: string | null): number { while (v == null) { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = "xy"; } return v.length; }
check("null_var_inner", f28("abc"), f28(null), "3 2");
function f29(v: string | null): number { while (v == null) { v = "xy"; } const r = v.length; v = "abc"; return r; }
check("null_var_after", f29("abc"), f29(null), "3 2");
function f30(v: string | null): number { while (v == null) v = "xy"; return v.length; }
check("null_var_nobrace", f30("abc"), f30(null), "3 2");
function f31(h: { v: string | null }): number { for (; h.v == null; ) { h.v = "xy"; } return h.v.length; }
check("null_field_for", f31({ v: "abc" }), f31({ v: null }), "3 2");
function f32(h: { v: string | null }): number { let n = 0; do { if (n++ > 0) h.v = "xy"; } while (h.v == null); return h.v.length; }
check("null_field_do", f32({ v: "abc" }), f32({ v: null }), "3 2");
function f33(h: { v: string | null }): number { while (h.v == null) { return -5; } return h.v.length; }
check("null_field_ret", f33({ v: "abc" }), f33({ v: null }), "3 -5");
function f34(h: { v: string | null }): number { let n = 0; while (h.v == null && n < 9) { h.v = "xy"; n++; } return n; }
check("null_field_cnt", f34({ v: "abc" }), f34({ v: null }), "0 1");
function f35(h: { v: string | null }): number { let n = 0; for (let i = 0; i < 2; i++) { while (h.v == null) { h.v = "xy"; } n += h.v.length; h.v = "abc"; } return n; }
check("null_field_twice", f35({ v: "abc" }), f35({ v: null }), "6 5");
function f36(h: { v: string | null }): number { out: while (h.v == null) { for (;;) { h.v = "xy"; continue out; } } return h.v.length; }
check("null_field_lab", f36({ v: "abc" }), f36({ v: null }), "3 2");
function f37(v: Q | null): number { for (; v === null; ) { v = new Q(); } return v.b; }
check("nullts_var_for", f37(new Q()), f37(null), "2 2");
function f38(v: Q | null): number { let n = 0; do { if (n++ > 0) v = new Q(); } while (v === null); return v.b; }
check("nullts_var_do", f38(new Q()), f38(null), "2 2");
function f39(v: Q | null): number { while (v === null) { return -5; } return v.b; }
check("nullts_var_ret", f39(new Q()), f39(null), "2 -5");
function f40(v: Q | null): number { let n = 0; while (v === null && n < 9) { v = new Q(); n++; } return n; }
check("nullts_var_cnt", f40(new Q()), f40(null), "0 1");
function f41(v: Q | null): number { let n = 0; for (let i = 0; i < 2; i++) { while (v === null) { v = new Q(); } n += v.b; v = new Q(); } return n; }
check("nullts_var_twice", f41(new Q()), f41(null), "4 4");
function f42(v: Q | null): number { out: while (v === null) { for (;;) { v = new Q(); continue out; } } return v.b; }
check("nullts_var_lab", f42(new Q()), f42(null), "2 2");
function f43(h: { v: Q | null }): number { while (h.v === null) { h.v = new Q(); } return h.v.b; }
check("nullts_field_while", f43({ v: new Q() }), f43({ v: null }), "2 2");
function f44(h: { v: Q | null }): number { for (let i = 0; h.v === null; i++) { h.v = new Q(); } return h.v.b; }
check("nullts_field_forinc", f44({ v: new Q() }), f44({ v: null }), "2 2");
function f45(h: { v: Q | null }): number { let n = 0; while (h.v === null) { n++; if (n < 3) continue; h.v = new Q(); } return h.v.b + n; }
check("nullts_field_cont", f45({ v: new Q() }), f45({ v: null }), "2 5");
function f46(h: { v: Q | null }): number { while (h.v === null) { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = new Q(); } return h.v.b; }
check("nullts_field_inner", f46({ v: new Q() }), f46({ v: null }), "2 2");
function f47(h: { v: Q | null }): number { while (h.v === null) { h.v = new Q(); } const r = h.v.b; h.v = new Q(); return r; }
check("nullts_field_after", f47({ v: new Q() }), f47({ v: null }), "2 2");
function f48(h: { v: Q | null }): number { while (h.v === null) h.v = new Q(); return h.v.b; }
check("nullts_field_nobrace", f48({ v: new Q() }), f48({ v: null }), "2 2");
function f49(v: string | undefined): number { while (v === undefined) { v = "xy"; } return v.length; }
check("undef_var_while", f49("abc"), f49(undefined), "3 2");
function f50(v: string | undefined): number { for (let i = 0; v === undefined; i++) { v = "xy"; } return v.length; }
check("undef_var_forinc", f50("abc"), f50(undefined), "3 2");
function f51(v: string | undefined): number { let n = 0; while (v === undefined) { n++; if (n < 3) continue; v = "xy"; } return v.length + n; }
check("undef_var_cont", f51("abc"), f51(undefined), "3 5");
function f52(v: string | undefined): number { while (v === undefined) { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = "xy"; } return v.length; }
check("undef_var_inner", f52("abc"), f52(undefined), "3 2");
function f53(v: string | undefined): number { while (v === undefined) { v = "xy"; } const r = v.length; v = "abc"; return r; }
check("undef_var_after", f53("abc"), f53(undefined), "3 2");
function f54(v: string | undefined): number { while (v === undefined) v = "xy"; return v.length; }
check("undef_var_nobrace", f54("abc"), f54(undefined), "3 2");
function f55(h: { v: string | undefined }): number { for (; h.v === undefined; ) { h.v = "xy"; } return h.v.length; }
check("undef_field_for", f55({ v: "abc" }), f55({ v: undefined }), "3 2");
function f56(h: { v: string | undefined }): number { let n = 0; do { if (n++ > 0) h.v = "xy"; } while (h.v === undefined); return h.v.length; }
check("undef_field_do", f56({ v: "abc" }), f56({ v: undefined }), "3 2");
function f57(h: { v: string | undefined }): number { while (h.v === undefined) { return -5; } return h.v.length; }
check("undef_field_ret", f57({ v: "abc" }), f57({ v: undefined }), "3 -5");
function f58(h: { v: string | undefined }): number { let n = 0; while (h.v === undefined && n < 9) { h.v = "xy"; n++; } return n; }
check("undef_field_cnt", f58({ v: "abc" }), f58({ v: undefined }), "0 1");
function f59(h: { v: string | undefined }): number { let n = 0; for (let i = 0; i < 2; i++) { while (h.v === undefined) { h.v = "xy"; } n += h.v.length; h.v = "abc"; } return n; }
check("undef_field_twice", f59({ v: "abc" }), f59({ v: undefined }), "6 5");
function f60(h: { v: string | undefined }): number { out: while (h.v === undefined) { for (;;) { h.v = "xy"; continue out; } } return h.v.length; }
check("undef_field_lab", f60({ v: "abc" }), f60({ v: undefined }), "3 2");
function f61(v: Q | null): number { for (; !v; ) { v = new Q(); } return v.b; }
check("truthy_var_for", f61(new Q()), f61(null), "2 2");
function f62(v: Q | null): number { let n = 0; do { if (n++ > 0) v = new Q(); } while (!v); return v.b; }
check("truthy_var_do", f62(new Q()), f62(null), "2 2");
function f63(v: Q | null): number { while (!v) { return -5; } return v.b; }
check("truthy_var_ret", f63(new Q()), f63(null), "2 -5");
function f64(v: Q | null): number { let n = 0; while (!v && n < 9) { v = new Q(); n++; } return n; }
check("truthy_var_cnt", f64(new Q()), f64(null), "0 1");
function f65(v: Q | null): number { let n = 0; for (let i = 0; i < 2; i++) { while (!v) { v = new Q(); } n += v.b; v = new Q(); } return n; }
check("truthy_var_twice", f65(new Q()), f65(null), "4 4");
function f66(v: Q | null): number { out: while (!v) { for (;;) { v = new Q(); continue out; } } return v.b; }
check("truthy_var_lab", f66(new Q()), f66(null), "2 2");
function f67(h: { v: Q | null }): number { while (!h.v) { h.v = new Q(); } return h.v.b; }
check("truthy_field_while", f67({ v: new Q() }), f67({ v: null }), "2 2");
function f68(h: { v: Q | null }): number { for (let i = 0; !h.v; i++) { h.v = new Q(); } return h.v.b; }
check("truthy_field_forinc", f68({ v: new Q() }), f68({ v: null }), "2 2");
function f69(h: { v: Q | null }): number { let n = 0; while (!h.v) { n++; if (n < 3) continue; h.v = new Q(); } return h.v.b + n; }
check("truthy_field_cont", f69({ v: new Q() }), f69({ v: null }), "2 5");
function f70(h: { v: Q | null }): number { while (!h.v) { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = new Q(); } return h.v.b; }
check("truthy_field_inner", f70({ v: new Q() }), f70({ v: null }), "2 2");
function f71(h: { v: Q | null }): number { while (!h.v) { h.v = new Q(); } const r = h.v.b; h.v = new Q(); return r; }
check("truthy_field_after", f71({ v: new Q() }), f71({ v: null }), "2 2");
function f72(h: { v: Q | null }): number { while (!h.v) h.v = new Q(); return h.v.b; }
check("truthy_field_nobrace", f72({ v: new Q() }), f72({ v: null }), "2 2");
function f73(v: string | number | boolean): number { while (typeof v == "number" || typeof v == "boolean") { v = "s"; } return v.length; }
check("or_var_while", f73("abc"), f73(true), "3 1");
function f74(v: string | number | boolean): number { for (let i = 0; typeof v == "number" || typeof v == "boolean"; i++) { v = "s"; } return v.length; }
check("or_var_forinc", f74("abc"), f74(true), "3 1");
function f75(v: string | number | boolean): number { let n = 0; while (typeof v == "number" || typeof v == "boolean") { n++; if (n < 3) continue; v = "s"; } return v.length + n; }
check("or_var_cont", f75("abc"), f75(true), "3 4");
function f76(v: string | number | boolean): number { while (typeof v == "number" || typeof v == "boolean") { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = "s"; } return v.length; }
check("or_var_inner", f76("abc"), f76(true), "3 1");
function f77(v: string | number | boolean): number { while (typeof v == "number" || typeof v == "boolean") { v = "s"; } const r = v.length; v = "abc"; return r; }
check("or_var_after", f77("abc"), f77(true), "3 1");
function f78(v: string | number | boolean): number { while (typeof v == "number" || typeof v == "boolean") v = "s"; return v.length; }
check("or_var_nobrace", f78("abc"), f78(true), "3 1");
function f79(h: { v: string | number | boolean }): number { for (; typeof h.v == "number" || typeof h.v == "boolean"; ) { h.v = "s"; } return h.v.length; }
check("or_field_for", f79({ v: "abc" }), f79({ v: true }), "3 1");
function f80(h: { v: string | number | boolean }): number { let n = 0; do { if (n++ > 0) h.v = "s"; } while (typeof h.v == "number" || typeof h.v == "boolean"); return h.v.length; }
check("or_field_do", f80({ v: "abc" }), f80({ v: true }), "3 1");
function f81(h: { v: string | number | boolean }): number { while (typeof h.v == "number" || typeof h.v == "boolean") { return -5; } return h.v.length; }
check("or_field_ret", f81({ v: "abc" }), f81({ v: true }), "3 -5");
function f82(h: { v: string | number | boolean }): number { let n = 0; while (typeof h.v == "number" || typeof h.v == "boolean" && n < 9) { h.v = "s"; n++; } return n; }
check("or_field_cnt", f82({ v: "abc" }), f82({ v: true }), "0 1");
function f83(h: { v: string | number | boolean }): number { let n = 0; for (let i = 0; i < 2; i++) { while (typeof h.v == "number" || typeof h.v == "boolean") { h.v = "s"; } n += h.v.length; h.v = "abc"; } return n; }
check("or_field_twice", f83({ v: "abc" }), f83({ v: true }), "6 4");
function f84(h: { v: string | number | boolean }): number { out: while (typeof h.v == "number" || typeof h.v == "boolean") { for (;;) { h.v = "s"; continue out; } } return h.v.length; }
check("or_field_lab", f84({ v: "abc" }), f84({ v: true }), "3 1");

// a `break` out of it, its own or by its label: not narrowed
function broken(v: string | number) { while (typeof v != "string") { if (v > 5) break; v = "abc"; } return typeof v == "string" ? v.length : -1; }
assert(broken(1) == 3 && broken(9) == -1 && broken("ab") == 2);
function brokenByLabel(v: string | number) { out: while (typeof v != "string") { for (;;) { if (v > 5) break out; v = "abc"; break; } } return typeof v == "string" ? v.length : -1; }
assert(brokenByLabel(1) == 3 && brokenByLabel(9) == -1);
// a name the loop declares is not the one of that name after it
function shadowed(v: string | number) { for (let v: string | number = 1; typeof v != "string"; ) { v = "s"; } return typeof v; }
assert(shadowed(4) == "number" && shadowed("x") == "string");
let top: string | number = 4;
for (let i = 0; typeof top != "string"; i++) { if (i > 1) top = "four"; }
assert(top.length == 4);

print(failed);
assert(failed == "");
print("done.");
