// a loop with no `break` out of it ends when its condition is false: what follows it is narrowed by that (#2932)

class P { a = 1; } class Q { b = 2; }
interface A { a: number } interface B { b: number } interface KX { kind: "x"; x: number } interface KY { kind: "y"; y: number }
function isB(v: A | B): v is B { return "b" in v; }

let failed = "";
function check(name: string, first: number, second: number, expected: string) {
    if (`${first} ${second}` != expected) failed += `${name}: ${first} ${second}, not ${expected}; `;
}

function f1(v: P | Q): number { for (; v instanceof P; ) { v = new Q(); } return v.b; }
check("inst_var_for", f1(new P()), f1(new Q()), "2 2");
function f2(v: P | Q): number { let n = 0; do { if (n++ > 0) v = new Q(); } while (v instanceof P); return v.b; }
check("inst_var_do", f2(new P()), f2(new Q()), "2 2");
function f3(v: P | Q): number { while (v instanceof P) { return -5; } return v.b; }
check("inst_var_ret", f3(new P()), f3(new Q()), "-5 2");
function f4(v: P | Q): number { let n = 0; while (v instanceof P && n < 9) { v = new Q(); n++; } return n; }
check("inst_var_cnt", f4(new P()), f4(new Q()), "1 0");
function f5(v: P | Q): number { let n = 0; for (let i = 0; i < 2; i++) { while (v instanceof P) { v = new Q(); } n += v.b; v = new P(); } return n; }
check("inst_var_twice", f5(new P()), f5(new Q()), "4 4");
function f6(v: P | Q): number { out: while (v instanceof P) { for (;;) { v = new Q(); continue out; } } return v.b; }
check("inst_var_lab", f6(new P()), f6(new Q()), "2 2");
function f7(h: { v: P | Q }): number { while (h.v instanceof P) { h.v = new Q(); } return h.v.b; }
check("inst_field_while", f7({ v: new P() }), f7({ v: new Q() }), "2 2");
function f8(h: { v: P | Q }): number { for (let i = 0; h.v instanceof P; i++) { h.v = new Q(); } return h.v.b; }
check("inst_field_forinc", f8({ v: new P() }), f8({ v: new Q() }), "2 2");
function f9(h: { v: P | Q }): number { let n = 0; while (h.v instanceof P) { n++; if (n < 3) continue; h.v = new Q(); } return h.v.b + n; }
check("inst_field_cont", f9({ v: new P() }), f9({ v: new Q() }), "5 2");
function f10(h: { v: P | Q }): number { while (h.v instanceof P) { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = new Q(); } return h.v.b; }
check("inst_field_inner", f10({ v: new P() }), f10({ v: new Q() }), "2 2");
function f11(h: { v: P | Q }): number { while (h.v instanceof P) { h.v = new Q(); } const r = h.v.b; h.v = new P(); return r; }
check("inst_field_after", f11({ v: new P() }), f11({ v: new Q() }), "2 2");
function f12(h: { v: P | Q }): number { while (h.v instanceof P) h.v = new Q(); return h.v.b; }
check("inst_field_nobrace", f12({ v: new P() }), f12({ v: new Q() }), "2 2");
function f13(v: P | Q): number { while (!(v instanceof Q)) { v = new Q(); } return v.b; }
check("notinst_var_while", f13(new P()), f13(new Q()), "2 2");
function f14(v: P | Q): number { for (let i = 0; !(v instanceof Q); i++) { v = new Q(); } return v.b; }
check("notinst_var_forinc", f14(new P()), f14(new Q()), "2 2");
function f15(v: P | Q): number { let n = 0; while (!(v instanceof Q)) { n++; if (n < 3) continue; v = new Q(); } return v.b + n; }
check("notinst_var_cont", f15(new P()), f15(new Q()), "5 2");
function f16(v: P | Q): number { while (!(v instanceof Q)) { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = new Q(); } return v.b; }
check("notinst_var_inner", f16(new P()), f16(new Q()), "2 2");
function f17(v: P | Q): number { while (!(v instanceof Q)) { v = new Q(); } const r = v.b; v = new P(); return r; }
check("notinst_var_after", f17(new P()), f17(new Q()), "2 2");
function f18(v: P | Q): number { while (!(v instanceof Q)) v = new Q(); return v.b; }
check("notinst_var_nobrace", f18(new P()), f18(new Q()), "2 2");
function f19(h: { v: P | Q }): number { for (; !(h.v instanceof Q); ) { h.v = new Q(); } return h.v.b; }
check("notinst_field_for", f19({ v: new P() }), f19({ v: new Q() }), "2 2");
function f20(h: { v: P | Q }): number { let n = 0; do { if (n++ > 0) h.v = new Q(); } while (!(h.v instanceof Q)); return h.v.b; }
check("notinst_field_do", f20({ v: new P() }), f20({ v: new Q() }), "2 2");
function f21(h: { v: P | Q }): number { while (!(h.v instanceof Q)) { return -5; } return h.v.b; }
check("notinst_field_ret", f21({ v: new P() }), f21({ v: new Q() }), "-5 2");
function f22(h: { v: P | Q }): number { let n = 0; while (!(h.v instanceof Q) && n < 9) { h.v = new Q(); n++; } return n; }
check("notinst_field_cnt", f22({ v: new P() }), f22({ v: new Q() }), "1 0");
function f23(h: { v: P | Q }): number { let n = 0; for (let i = 0; i < 2; i++) { while (!(h.v instanceof Q)) { h.v = new Q(); } n += h.v.b; h.v = new P(); } return n; }
check("notinst_field_twice", f23({ v: new P() }), f23({ v: new Q() }), "4 4");
function f24(h: { v: P | Q }): number { out: while (!(h.v instanceof Q)) { for (;;) { h.v = new Q(); continue out; } } return h.v.b; }
check("notinst_field_lab", f24({ v: new P() }), f24({ v: new Q() }), "2 2");
function f25(v: A | B): number { for (; !("b" in v); ) { v = { b: 7 }; } return v.b; }
check("in_var_for", f25({ a: 1 }), f25({ b: 2 }), "7 2");
function f26(v: A | B): number { let n = 0; do { if (n++ > 0) v = { b: 7 }; } while (!("b" in v)); return v.b; }
check("in_var_do", f26({ a: 1 }), f26({ b: 2 }), "7 2");
function f27(v: A | B): number { while (!("b" in v)) { return -5; } return v.b; }
check("in_var_ret", f27({ a: 1 }), f27({ b: 2 }), "-5 2");
function f28(v: A | B): number { let n = 0; while (!("b" in v) && n < 9) { v = { b: 7 }; n++; } return n; }
check("in_var_cnt", f28({ a: 1 }), f28({ b: 2 }), "1 0");
function f29(v: A | B): number { let n = 0; for (let i = 0; i < 2; i++) { while (!("b" in v)) { v = { b: 7 }; } n += v.b; v = { a: 1 }; } return n; }
check("in_var_twice", f29({ a: 1 }), f29({ b: 2 }), "14 9");
function f30(v: A | B): number { out: while (!("b" in v)) { for (;;) { v = { b: 7 }; continue out; } } return v.b; }
check("in_var_lab", f30({ a: 1 }), f30({ b: 2 }), "7 2");
function f31(h: { v: A | B }): number { while (!("b" in h.v)) { h.v = { b: 7 }; } return h.v.b; }
check("in_field_while", f31({ v: { a: 1 } }), f31({ v: { b: 2 } }), "7 2");
function f32(h: { v: A | B }): number { for (let i = 0; !("b" in h.v); i++) { h.v = { b: 7 }; } return h.v.b; }
check("in_field_forinc", f32({ v: { a: 1 } }), f32({ v: { b: 2 } }), "7 2");
function f33(h: { v: A | B }): number { let n = 0; while (!("b" in h.v)) { n++; if (n < 3) continue; h.v = { b: 7 }; } return h.v.b + n; }
check("in_field_cont", f33({ v: { a: 1 } }), f33({ v: { b: 2 } }), "10 2");
function f34(h: { v: A | B }): number { while (!("b" in h.v)) { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = { b: 7 }; } return h.v.b; }
check("in_field_inner", f34({ v: { a: 1 } }), f34({ v: { b: 2 } }), "7 2");
function f35(h: { v: A | B }): number { while (!("b" in h.v)) { h.v = { b: 7 }; } const r = h.v.b; h.v = { a: 1 }; return r; }
check("in_field_after", f35({ v: { a: 1 } }), f35({ v: { b: 2 } }), "7 2");
function f36(h: { v: A | B }): number { while (!("b" in h.v)) h.v = { b: 7 }; return h.v.b; }
check("in_field_nobrace", f36({ v: { a: 1 } }), f36({ v: { b: 2 } }), "7 2");
function f37(v: A | B): number { while ("a" in v) { v = { b: 7 }; } return v.b; }
check("in2_var_while", f37({ a: 1 }), f37({ b: 2 }), "7 2");
function f38(v: A | B): number { for (let i = 0; "a" in v; i++) { v = { b: 7 }; } return v.b; }
check("in2_var_forinc", f38({ a: 1 }), f38({ b: 2 }), "7 2");
function f39(v: A | B): number { let n = 0; while ("a" in v) { n++; if (n < 3) continue; v = { b: 7 }; } return v.b + n; }
check("in2_var_cont", f39({ a: 1 }), f39({ b: 2 }), "10 2");
function f40(v: A | B): number { while ("a" in v) { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = { b: 7 }; } return v.b; }
check("in2_var_inner", f40({ a: 1 }), f40({ b: 2 }), "7 2");
function f41(v: A | B): number { while ("a" in v) { v = { b: 7 }; } const r = v.b; v = { a: 1 }; return r; }
check("in2_var_after", f41({ a: 1 }), f41({ b: 2 }), "7 2");
function f42(v: A | B): number { while ("a" in v) v = { b: 7 }; return v.b; }
check("in2_var_nobrace", f42({ a: 1 }), f42({ b: 2 }), "7 2");
function f43(h: { v: A | B }): number { for (; "a" in h.v; ) { h.v = { b: 7 }; } return h.v.b; }
check("in2_field_for", f43({ v: { a: 1 } }), f43({ v: { b: 2 } }), "7 2");
function f44(h: { v: A | B }): number { let n = 0; do { if (n++ > 0) h.v = { b: 7 }; } while ("a" in h.v); return h.v.b; }
check("in2_field_do", f44({ v: { a: 1 } }), f44({ v: { b: 2 } }), "7 2");
function f45(h: { v: A | B }): number { while ("a" in h.v) { return -5; } return h.v.b; }
check("in2_field_ret", f45({ v: { a: 1 } }), f45({ v: { b: 2 } }), "-5 2");
function f46(h: { v: A | B }): number { let n = 0; while ("a" in h.v && n < 9) { h.v = { b: 7 }; n++; } return n; }
check("in2_field_cnt", f46({ v: { a: 1 } }), f46({ v: { b: 2 } }), "1 0");
function f47(h: { v: A | B }): number { let n = 0; for (let i = 0; i < 2; i++) { while ("a" in h.v) { h.v = { b: 7 }; } n += h.v.b; h.v = { a: 1 }; } return n; }
check("in2_field_twice", f47({ v: { a: 1 } }), f47({ v: { b: 2 } }), "14 9");
function f48(h: { v: A | B }): number { out: while ("a" in h.v) { for (;;) { h.v = { b: 7 }; continue out; } } return h.v.b; }
check("in2_field_lab", f48({ v: { a: 1 } }), f48({ v: { b: 2 } }), "7 2");
function f49(v: A | B): number { for (; !isB(v); ) { v = { b: 7 }; } return v.b; }
check("pred_var_for", f49({ a: 1 }), f49({ b: 2 }), "7 2");
function f50(v: A | B): number { let n = 0; do { if (n++ > 0) v = { b: 7 }; } while (!isB(v)); return v.b; }
check("pred_var_do", f50({ a: 1 }), f50({ b: 2 }), "7 2");
function f51(v: A | B): number { while (!isB(v)) { return -5; } return v.b; }
check("pred_var_ret", f51({ a: 1 }), f51({ b: 2 }), "-5 2");
function f52(v: A | B): number { let n = 0; while (!isB(v) && n < 9) { v = { b: 7 }; n++; } return n; }
check("pred_var_cnt", f52({ a: 1 }), f52({ b: 2 }), "1 0");
function f53(v: A | B): number { let n = 0; for (let i = 0; i < 2; i++) { while (!isB(v)) { v = { b: 7 }; } n += v.b; v = { a: 1 }; } return n; }
check("pred_var_twice", f53({ a: 1 }), f53({ b: 2 }), "14 9");
function f54(v: A | B): number { out: while (!isB(v)) { for (;;) { v = { b: 7 }; continue out; } } return v.b; }
check("pred_var_lab", f54({ a: 1 }), f54({ b: 2 }), "7 2");
function f55(h: { v: A | B }): number { while (!isB(h.v)) { h.v = { b: 7 }; } return h.v.b; }
check("pred_field_while", f55({ v: { a: 1 } }), f55({ v: { b: 2 } }), "7 2");
function f56(h: { v: A | B }): number { for (let i = 0; !isB(h.v); i++) { h.v = { b: 7 }; } return h.v.b; }
check("pred_field_forinc", f56({ v: { a: 1 } }), f56({ v: { b: 2 } }), "7 2");
function f57(h: { v: A | B }): number { let n = 0; while (!isB(h.v)) { n++; if (n < 3) continue; h.v = { b: 7 }; } return h.v.b + n; }
check("pred_field_cont", f57({ v: { a: 1 } }), f57({ v: { b: 2 } }), "10 2");
function f58(h: { v: A | B }): number { while (!isB(h.v)) { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = { b: 7 }; } return h.v.b; }
check("pred_field_inner", f58({ v: { a: 1 } }), f58({ v: { b: 2 } }), "7 2");
function f59(h: { v: A | B }): number { while (!isB(h.v)) { h.v = { b: 7 }; } const r = h.v.b; h.v = { a: 1 }; return r; }
check("pred_field_after", f59({ v: { a: 1 } }), f59({ v: { b: 2 } }), "7 2");
function f60(h: { v: A | B }): number { while (!isB(h.v)) h.v = { b: 7 }; return h.v.b; }
check("pred_field_nobrace", f60({ v: { a: 1 } }), f60({ v: { b: 2 } }), "7 2");
function f61(v: KX | KY): number { while (v.kind == "x") { v = { kind: "y", y: 4 }; } return v.y; }
check("tag_var_while", f61({ kind: "x", x: 1 }), f61({ kind: "y", y: 2 }), "4 2");
function f62(v: KX | KY): number { for (let i = 0; v.kind == "x"; i++) { v = { kind: "y", y: 4 }; } return v.y; }
check("tag_var_forinc", f62({ kind: "x", x: 1 }), f62({ kind: "y", y: 2 }), "4 2");
function f63(v: KX | KY): number { let n = 0; while (v.kind == "x") { n++; if (n < 3) continue; v = { kind: "y", y: 4 }; } return v.y + n; }
check("tag_var_cont", f63({ kind: "x", x: 1 }), f63({ kind: "y", y: 2 }), "7 2");
function f64(v: KX | KY): number { while (v.kind == "x") { for (let i = 0; i < 3; i++) { if (i == 1) break; } v = { kind: "y", y: 4 }; } return v.y; }
check("tag_var_inner", f64({ kind: "x", x: 1 }), f64({ kind: "y", y: 2 }), "4 2");
function f65(v: KX | KY): number { while (v.kind == "x") { v = { kind: "y", y: 4 }; } const r = v.y; v = { kind: "x", x: 1 }; return r; }
check("tag_var_after", f65({ kind: "x", x: 1 }), f65({ kind: "y", y: 2 }), "4 2");
function f66(v: KX | KY): number { while (v.kind == "x") v = { kind: "y", y: 4 }; return v.y; }
check("tag_var_nobrace", f66({ kind: "x", x: 1 }), f66({ kind: "y", y: 2 }), "4 2");
function f67(h: { v: KX | KY }): number { for (; h.v.kind == "x"; ) { h.v = { kind: "y", y: 4 }; } return h.v.y; }
check("tag_field_for", f67({ v: { kind: "x", x: 1 } }), f67({ v: { kind: "y", y: 2 } }), "4 2");
function f68(h: { v: KX | KY }): number { let n = 0; do { if (n++ > 0) h.v = { kind: "y", y: 4 }; } while (h.v.kind == "x"); return h.v.y; }
check("tag_field_do", f68({ v: { kind: "x", x: 1 } }), f68({ v: { kind: "y", y: 2 } }), "4 2");
function f69(h: { v: KX | KY }): number { while (h.v.kind == "x") { return -5; } return h.v.y; }
check("tag_field_ret", f69({ v: { kind: "x", x: 1 } }), f69({ v: { kind: "y", y: 2 } }), "-5 2");
function f70(h: { v: KX | KY }): number { let n = 0; while (h.v.kind == "x" && n < 9) { h.v = { kind: "y", y: 4 }; n++; } return n; }
check("tag_field_cnt", f70({ v: { kind: "x", x: 1 } }), f70({ v: { kind: "y", y: 2 } }), "1 0");
function f71(h: { v: KX | KY }): number { let n = 0; for (let i = 0; i < 2; i++) { while (h.v.kind == "x") { h.v = { kind: "y", y: 4 }; } n += h.v.y; h.v = { kind: "x", x: 1 }; } return n; }
check("tag_field_twice", f71({ v: { kind: "x", x: 1 } }), f71({ v: { kind: "y", y: 2 } }), "8 6");
function f72(h: { v: KX | KY }): number { out: while (h.v.kind == "x") { for (;;) { h.v = { kind: "y", y: 4 }; continue out; } } return h.v.y; }
check("tag_field_lab", f72({ v: { kind: "x", x: 1 } }), f72({ v: { kind: "y", y: 2 } }), "4 2");
function f73(v: KX | KY): number { for (; v.kind != "y"; ) { v = { kind: "y", y: 4 }; } return v.y; }
check("tagne_var_for", f73({ kind: "x", x: 1 }), f73({ kind: "y", y: 2 }), "4 2");
function f74(v: KX | KY): number { let n = 0; do { if (n++ > 0) v = { kind: "y", y: 4 }; } while (v.kind != "y"); return v.y; }
check("tagne_var_do", f74({ kind: "x", x: 1 }), f74({ kind: "y", y: 2 }), "4 2");
function f75(v: KX | KY): number { while (v.kind != "y") { return -5; } return v.y; }
check("tagne_var_ret", f75({ kind: "x", x: 1 }), f75({ kind: "y", y: 2 }), "-5 2");
function f76(v: KX | KY): number { let n = 0; while (v.kind != "y" && n < 9) { v = { kind: "y", y: 4 }; n++; } return n; }
check("tagne_var_cnt", f76({ kind: "x", x: 1 }), f76({ kind: "y", y: 2 }), "1 0");
function f77(v: KX | KY): number { let n = 0; for (let i = 0; i < 2; i++) { while (v.kind != "y") { v = { kind: "y", y: 4 }; } n += v.y; v = { kind: "x", x: 1 }; } return n; }
check("tagne_var_twice", f77({ kind: "x", x: 1 }), f77({ kind: "y", y: 2 }), "8 6");
function f78(v: KX | KY): number { out: while (v.kind != "y") { for (;;) { v = { kind: "y", y: 4 }; continue out; } } return v.y; }
check("tagne_var_lab", f78({ kind: "x", x: 1 }), f78({ kind: "y", y: 2 }), "4 2");
function f79(h: { v: KX | KY }): number { while (h.v.kind != "y") { h.v = { kind: "y", y: 4 }; } return h.v.y; }
check("tagne_field_while", f79({ v: { kind: "x", x: 1 } }), f79({ v: { kind: "y", y: 2 } }), "4 2");
function f80(h: { v: KX | KY }): number { for (let i = 0; h.v.kind != "y"; i++) { h.v = { kind: "y", y: 4 }; } return h.v.y; }
check("tagne_field_forinc", f80({ v: { kind: "x", x: 1 } }), f80({ v: { kind: "y", y: 2 } }), "4 2");
function f81(h: { v: KX | KY }): number { let n = 0; while (h.v.kind != "y") { n++; if (n < 3) continue; h.v = { kind: "y", y: 4 }; } return h.v.y + n; }
check("tagne_field_cont", f81({ v: { kind: "x", x: 1 } }), f81({ v: { kind: "y", y: 2 } }), "7 2");
function f82(h: { v: KX | KY }): number { while (h.v.kind != "y") { for (let i = 0; i < 3; i++) { if (i == 1) break; } h.v = { kind: "y", y: 4 }; } return h.v.y; }
check("tagne_field_inner", f82({ v: { kind: "x", x: 1 } }), f82({ v: { kind: "y", y: 2 } }), "4 2");
function f83(h: { v: KX | KY }): number { while (h.v.kind != "y") { h.v = { kind: "y", y: 4 }; } const r = h.v.y; h.v = { kind: "x", x: 1 }; return r; }
check("tagne_field_after", f83({ v: { kind: "x", x: 1 } }), f83({ v: { kind: "y", y: 2 } }), "4 2");
function f84(h: { v: KX | KY }): number { while (h.v.kind != "y") h.v = { kind: "y", y: 4 }; return h.v.y; }
check("tagne_field_nobrace", f84({ v: { kind: "x", x: 1 } }), f84({ v: { kind: "y", y: 2 } }), "4 2");

print(failed);
assert(failed == "");
print("done.");
