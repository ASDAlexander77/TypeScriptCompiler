// `"b" in v`, and a type predicate, narrow `v` - a variable, a field, an element - also after `!`, in `||` and `&&`, and for a union of interfaces (#2930)

interface A { a: number } interface B { b: number } interface D { b: number; d: number }
class CA { a = 1.5; } class CB { b = 2.5; } class CC { b = 3.5; c = 4.5; }
class H<T> { v: T; constructor(v: T) { this.v = v; } }
function isB(v: A | B): v is B { return "b" in v; }
function isCB(v: CA | CB): v is CB { return v instanceof CB; }

let failed = "";
function check(name: string, first: number, second: number, expected: string) {
    if (`${first} ${second}` != expected) failed += `${name}: ${first} ${second}, not ${expected}; `;
}

function f0(v: A | B): number { if ("b" in v) return v.b; else return v.a; }
check("var_in_ifelse", f0({ a: 1 }), f0({ b: 2 }), "1 2");
function f1(v: A | B): number { if ("b" in v) { return v.b; } return v.a; }
check("var_in_ret", f1({ a: 1 }), f1({ b: 2 }), "1 2");
function f2(v: A | B): number { if (!("b" in v)) { return v.a; } return v.b; }
check("var_in_nret", f2({ a: 1 }), f2({ b: 2 }), "1 2");
function f3(v: A | B): number { if (!("b" in v)) return v.a; else return v.b; }
check("var_in_nifelse", f3({ a: 1 }), f3({ b: 2 }), "1 2");
function f4(v: A | B): number { return "b" in v ? v.b : v.a; }
check("var_in_tern", f4({ a: 1 }), f4({ b: 2 }), "1 2");
function f5(v: A | B): number { return !("b" in v) ? v.a : v.b; }
check("var_in_ntern", f5({ a: 1 }), f5({ b: 2 }), "1 2");
function f6(v: A | B): number { return !("b" in v) || v.b > 2 ? 1 : 0; }
check("var_in_nor", f6({ a: 1 }), f6({ b: 2 }), "1 0");
function f7(v: A | B): number { return !("b" in v) && v.a > 0 ? 1 : 0; }
check("var_in_nand", f7({ a: 1 }), f7({ b: 2 }), "1 0");
function f8(v: A | B): number { return "b" in v && v.b > 2 ? 1 : 0; }
check("var_in_and", f8({ a: 1 }), f8({ b: 2 }), "0 0");
function f9(v: A | B): number { if (!!("b" in v)) return v.b; return v.a; }
check("var_in_nn", f9({ a: 1 }), f9({ b: 2 }), "1 2");
function f10(v: A | B): number { if ("b" in v && v.b > 0) return v.b; return -1; }
check("var_in_andbody", f10({ a: 1 }), f10({ b: 2 }), "-1 2");
function f11(v: A | B): number { if (!("b" in v) && v.a > 0) return v.a; return -1; }
check("var_in_nandbody", f11({ a: 1 }), f11({ b: 2 }), "1 -1");
function f12(v: A | B): number { if ("b" in v && "b" in v) return v.b; else return -2; }
check("var_in_both", f12({ a: 1 }), f12({ b: 2 }), "-2 2");
function f13(v: A | B): number { if (!(!("b" in v) || v.b > 99)) return v.b; return 0; }
check("var_in_nornor", f13({ a: 1 }), f13({ b: 2 }), "0 2");
function f14(v: A | B): number { if (!("b" in v) || v.b < 0) return -1; return v.b; }
check("var_in_ororelse", f14({ a: 1 }), f14({ b: 2 }), "-1 2");
function f15(v: A | B): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in v)) { n += v.a; continue; } n += v.b; } return n; }
check("var_in_loop", f15({ a: 1 }), f15({ b: 2 }), "2 4");
function f16(v: A | B): number { if (isB(v)) return v.b; else return v.a; }
check("var_pred_ifelse", f16({ a: 1 }), f16({ b: 2 }), "1 2");
function f17(v: A | B): number { if (isB(v)) { return v.b; } return v.a; }
check("var_pred_ret", f17({ a: 1 }), f17({ b: 2 }), "1 2");
function f18(v: A | B): number { if (!(isB(v))) { return v.a; } return v.b; }
check("var_pred_nret", f18({ a: 1 }), f18({ b: 2 }), "1 2");
function f19(v: A | B): number { if (!(isB(v))) return v.a; else return v.b; }
check("var_pred_nifelse", f19({ a: 1 }), f19({ b: 2 }), "1 2");
function f20(v: A | B): number { return isB(v) ? v.b : v.a; }
check("var_pred_tern", f20({ a: 1 }), f20({ b: 2 }), "1 2");
function f21(v: A | B): number { return !(isB(v)) ? v.a : v.b; }
check("var_pred_ntern", f21({ a: 1 }), f21({ b: 2 }), "1 2");
function f22(v: A | B): number { return !(isB(v)) || v.b > 2 ? 1 : 0; }
check("var_pred_nor", f22({ a: 1 }), f22({ b: 2 }), "1 0");
function f23(v: A | B): number { return !(isB(v)) && v.a > 0 ? 1 : 0; }
check("var_pred_nand", f23({ a: 1 }), f23({ b: 2 }), "1 0");
function f24(v: A | B): number { return isB(v) && v.b > 2 ? 1 : 0; }
check("var_pred_and", f24({ a: 1 }), f24({ b: 2 }), "0 0");
function f25(v: A | B): number { if (!!(isB(v))) return v.b; return v.a; }
check("var_pred_nn", f25({ a: 1 }), f25({ b: 2 }), "1 2");
function f26(v: A | B): number { if (isB(v) && v.b > 0) return v.b; return -1; }
check("var_pred_andbody", f26({ a: 1 }), f26({ b: 2 }), "-1 2");
function f27(v: A | B): number { if (!(isB(v)) && v.a > 0) return v.a; return -1; }
check("var_pred_nandbody", f27({ a: 1 }), f27({ b: 2 }), "1 -1");
function f28(v: A | B): number { if (isB(v) && isB(v)) return v.b; else return -2; }
check("var_pred_both", f28({ a: 1 }), f28({ b: 2 }), "-2 2");
function f29(v: A | B): number { if (!(!(isB(v)) || v.b > 99)) return v.b; return 0; }
check("var_pred_nornor", f29({ a: 1 }), f29({ b: 2 }), "0 2");
function f30(v: A | B): number { if (!(isB(v)) || v.b < 0) return -1; return v.b; }
check("var_pred_ororelse", f30({ a: 1 }), f30({ b: 2 }), "-1 2");
function f31(v: A | B): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isB(v))) { n += v.a; continue; } n += v.b; } return n; }
check("var_pred_loop", f31({ a: 1 }), f31({ b: 2 }), "2 4");
function f32(h: { v: A | B }): number { if ("b" in h.v) return h.v.b; else return h.v.a; }
check("field_in_ifelse", f32({ v: { a: 1 } }), f32({ v: { b: 2 } }), "1 2");
function f33(h: { v: A | B }): number { if ("b" in h.v) { return h.v.b; } return h.v.a; }
check("field_in_ret", f33({ v: { a: 1 } }), f33({ v: { b: 2 } }), "1 2");
function f34(h: { v: A | B }): number { if (!("b" in h.v)) { return h.v.a; } return h.v.b; }
check("field_in_nret", f34({ v: { a: 1 } }), f34({ v: { b: 2 } }), "1 2");
function f35(h: { v: A | B }): number { if (!("b" in h.v)) return h.v.a; else return h.v.b; }
check("field_in_nifelse", f35({ v: { a: 1 } }), f35({ v: { b: 2 } }), "1 2");
function f36(h: { v: A | B }): number { return "b" in h.v ? h.v.b : h.v.a; }
check("field_in_tern", f36({ v: { a: 1 } }), f36({ v: { b: 2 } }), "1 2");
function f37(h: { v: A | B }): number { return !("b" in h.v) ? h.v.a : h.v.b; }
check("field_in_ntern", f37({ v: { a: 1 } }), f37({ v: { b: 2 } }), "1 2");
function f38(h: { v: A | B }): number { return !("b" in h.v) || h.v.b > 2 ? 1 : 0; }
check("field_in_nor", f38({ v: { a: 1 } }), f38({ v: { b: 2 } }), "1 0");
function f39(h: { v: A | B }): number { return !("b" in h.v) && h.v.a > 0 ? 1 : 0; }
check("field_in_nand", f39({ v: { a: 1 } }), f39({ v: { b: 2 } }), "1 0");
function f40(h: { v: A | B }): number { return "b" in h.v && h.v.b > 2 ? 1 : 0; }
check("field_in_and", f40({ v: { a: 1 } }), f40({ v: { b: 2 } }), "0 0");
function f41(h: { v: A | B }): number { if (!!("b" in h.v)) return h.v.b; return h.v.a; }
check("field_in_nn", f41({ v: { a: 1 } }), f41({ v: { b: 2 } }), "1 2");
function f42(h: { v: A | B }): number { if ("b" in h.v && h.v.b > 0) return h.v.b; return -1; }
check("field_in_andbody", f42({ v: { a: 1 } }), f42({ v: { b: 2 } }), "-1 2");
function f43(h: { v: A | B }): number { if (!("b" in h.v) && h.v.a > 0) return h.v.a; return -1; }
check("field_in_nandbody", f43({ v: { a: 1 } }), f43({ v: { b: 2 } }), "1 -1");
function f44(h: { v: A | B }): number { if ("b" in h.v && "b" in h.v) return h.v.b; else return -2; }
check("field_in_both", f44({ v: { a: 1 } }), f44({ v: { b: 2 } }), "-2 2");
function f45(h: { v: A | B }): number { if (!(!("b" in h.v) || h.v.b > 99)) return h.v.b; return 0; }
check("field_in_nornor", f45({ v: { a: 1 } }), f45({ v: { b: 2 } }), "0 2");
function f46(h: { v: A | B }): number { if (!("b" in h.v) || h.v.b < 0) return -1; return h.v.b; }
check("field_in_ororelse", f46({ v: { a: 1 } }), f46({ v: { b: 2 } }), "-1 2");
function f47(h: { v: A | B }): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in h.v)) { n += h.v.a; continue; } n += h.v.b; } return n; }
check("field_in_loop", f47({ v: { a: 1 } }), f47({ v: { b: 2 } }), "2 4");
function f48(h: { v: A | B }): number { if (isB(h.v)) return h.v.b; else return h.v.a; }
check("field_pred_ifelse", f48({ v: { a: 1 } }), f48({ v: { b: 2 } }), "1 2");
function f49(h: { v: A | B }): number { if (isB(h.v)) { return h.v.b; } return h.v.a; }
check("field_pred_ret", f49({ v: { a: 1 } }), f49({ v: { b: 2 } }), "1 2");
function f50(h: { v: A | B }): number { if (!(isB(h.v))) { return h.v.a; } return h.v.b; }
check("field_pred_nret", f50({ v: { a: 1 } }), f50({ v: { b: 2 } }), "1 2");
function f51(h: { v: A | B }): number { if (!(isB(h.v))) return h.v.a; else return h.v.b; }
check("field_pred_nifelse", f51({ v: { a: 1 } }), f51({ v: { b: 2 } }), "1 2");
function f52(h: { v: A | B }): number { return isB(h.v) ? h.v.b : h.v.a; }
check("field_pred_tern", f52({ v: { a: 1 } }), f52({ v: { b: 2 } }), "1 2");
function f53(h: { v: A | B }): number { return !(isB(h.v)) ? h.v.a : h.v.b; }
check("field_pred_ntern", f53({ v: { a: 1 } }), f53({ v: { b: 2 } }), "1 2");
function f54(h: { v: A | B }): number { return !(isB(h.v)) || h.v.b > 2 ? 1 : 0; }
check("field_pred_nor", f54({ v: { a: 1 } }), f54({ v: { b: 2 } }), "1 0");
function f55(h: { v: A | B }): number { return !(isB(h.v)) && h.v.a > 0 ? 1 : 0; }
check("field_pred_nand", f55({ v: { a: 1 } }), f55({ v: { b: 2 } }), "1 0");
function f56(h: { v: A | B }): number { return isB(h.v) && h.v.b > 2 ? 1 : 0; }
check("field_pred_and", f56({ v: { a: 1 } }), f56({ v: { b: 2 } }), "0 0");
function f57(h: { v: A | B }): number { if (!!(isB(h.v))) return h.v.b; return h.v.a; }
check("field_pred_nn", f57({ v: { a: 1 } }), f57({ v: { b: 2 } }), "1 2");
function f58(h: { v: A | B }): number { if (isB(h.v) && h.v.b > 0) return h.v.b; return -1; }
check("field_pred_andbody", f58({ v: { a: 1 } }), f58({ v: { b: 2 } }), "-1 2");
function f59(h: { v: A | B }): number { if (!(isB(h.v)) && h.v.a > 0) return h.v.a; return -1; }
check("field_pred_nandbody", f59({ v: { a: 1 } }), f59({ v: { b: 2 } }), "1 -1");
function f60(h: { v: A | B }): number { if (isB(h.v) && isB(h.v)) return h.v.b; else return -2; }
check("field_pred_both", f60({ v: { a: 1 } }), f60({ v: { b: 2 } }), "-2 2");
function f61(h: { v: A | B }): number { if (!(!(isB(h.v)) || h.v.b > 99)) return h.v.b; return 0; }
check("field_pred_nornor", f61({ v: { a: 1 } }), f61({ v: { b: 2 } }), "0 2");
function f62(h: { v: A | B }): number { if (!(isB(h.v)) || h.v.b < 0) return -1; return h.v.b; }
check("field_pred_ororelse", f62({ v: { a: 1 } }), f62({ v: { b: 2 } }), "-1 2");
function f63(h: { v: A | B }): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isB(h.v))) { n += h.v.a; continue; } n += h.v.b; } return n; }
check("field_pred_loop", f63({ v: { a: 1 } }), f63({ v: { b: 2 } }), "2 4");
class M64 { v: A | B; constructor(v: A | B) { this.v = v; } f64(): number { if ("b" in this.v) return this.v.b; else return this.v.a; } }
check("this_in_ifelse", new M64({ a: 1 }).f64(), new M64({ b: 2 }).f64(), "1 2");
class M65 { v: A | B; constructor(v: A | B) { this.v = v; } f65(): number { if ("b" in this.v) { return this.v.b; } return this.v.a; } }
check("this_in_ret", new M65({ a: 1 }).f65(), new M65({ b: 2 }).f65(), "1 2");
class M66 { v: A | B; constructor(v: A | B) { this.v = v; } f66(): number { if (!("b" in this.v)) { return this.v.a; } return this.v.b; } }
check("this_in_nret", new M66({ a: 1 }).f66(), new M66({ b: 2 }).f66(), "1 2");
class M67 { v: A | B; constructor(v: A | B) { this.v = v; } f67(): number { if (!("b" in this.v)) return this.v.a; else return this.v.b; } }
check("this_in_nifelse", new M67({ a: 1 }).f67(), new M67({ b: 2 }).f67(), "1 2");
class M68 { v: A | B; constructor(v: A | B) { this.v = v; } f68(): number { return "b" in this.v ? this.v.b : this.v.a; } }
check("this_in_tern", new M68({ a: 1 }).f68(), new M68({ b: 2 }).f68(), "1 2");
class M69 { v: A | B; constructor(v: A | B) { this.v = v; } f69(): number { return !("b" in this.v) ? this.v.a : this.v.b; } }
check("this_in_ntern", new M69({ a: 1 }).f69(), new M69({ b: 2 }).f69(), "1 2");
class M70 { v: A | B; constructor(v: A | B) { this.v = v; } f70(): number { return !("b" in this.v) || this.v.b > 2 ? 1 : 0; } }
check("this_in_nor", new M70({ a: 1 }).f70(), new M70({ b: 2 }).f70(), "1 0");
class M71 { v: A | B; constructor(v: A | B) { this.v = v; } f71(): number { return !("b" in this.v) && this.v.a > 0 ? 1 : 0; } }
check("this_in_nand", new M71({ a: 1 }).f71(), new M71({ b: 2 }).f71(), "1 0");
class M72 { v: A | B; constructor(v: A | B) { this.v = v; } f72(): number { return "b" in this.v && this.v.b > 2 ? 1 : 0; } }
check("this_in_and", new M72({ a: 1 }).f72(), new M72({ b: 2 }).f72(), "0 0");
class M73 { v: A | B; constructor(v: A | B) { this.v = v; } f73(): number { if (!!("b" in this.v)) return this.v.b; return this.v.a; } }
check("this_in_nn", new M73({ a: 1 }).f73(), new M73({ b: 2 }).f73(), "1 2");
class M74 { v: A | B; constructor(v: A | B) { this.v = v; } f74(): number { if ("b" in this.v && this.v.b > 0) return this.v.b; return -1; } }
check("this_in_andbody", new M74({ a: 1 }).f74(), new M74({ b: 2 }).f74(), "-1 2");
class M75 { v: A | B; constructor(v: A | B) { this.v = v; } f75(): number { if (!("b" in this.v) && this.v.a > 0) return this.v.a; return -1; } }
check("this_in_nandbody", new M75({ a: 1 }).f75(), new M75({ b: 2 }).f75(), "1 -1");
class M76 { v: A | B; constructor(v: A | B) { this.v = v; } f76(): number { if ("b" in this.v && "b" in this.v) return this.v.b; else return -2; } }
check("this_in_both", new M76({ a: 1 }).f76(), new M76({ b: 2 }).f76(), "-2 2");
class M77 { v: A | B; constructor(v: A | B) { this.v = v; } f77(): number { if (!(!("b" in this.v) || this.v.b > 99)) return this.v.b; return 0; } }
check("this_in_nornor", new M77({ a: 1 }).f77(), new M77({ b: 2 }).f77(), "0 2");
class M78 { v: A | B; constructor(v: A | B) { this.v = v; } f78(): number { if (!("b" in this.v) || this.v.b < 0) return -1; return this.v.b; } }
check("this_in_ororelse", new M78({ a: 1 }).f78(), new M78({ b: 2 }).f78(), "-1 2");
class M79 { v: A | B; constructor(v: A | B) { this.v = v; } f79(): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in this.v)) { n += this.v.a; continue; } n += this.v.b; } return n; } }
check("this_in_loop", new M79({ a: 1 }).f79(), new M79({ b: 2 }).f79(), "2 4");
class M80 { v: A | B; constructor(v: A | B) { this.v = v; } f80(): number { if (isB(this.v)) return this.v.b; else return this.v.a; } }
check("this_pred_ifelse", new M80({ a: 1 }).f80(), new M80({ b: 2 }).f80(), "1 2");
class M81 { v: A | B; constructor(v: A | B) { this.v = v; } f81(): number { if (isB(this.v)) { return this.v.b; } return this.v.a; } }
check("this_pred_ret", new M81({ a: 1 }).f81(), new M81({ b: 2 }).f81(), "1 2");
class M82 { v: A | B; constructor(v: A | B) { this.v = v; } f82(): number { if (!(isB(this.v))) { return this.v.a; } return this.v.b; } }
check("this_pred_nret", new M82({ a: 1 }).f82(), new M82({ b: 2 }).f82(), "1 2");
class M83 { v: A | B; constructor(v: A | B) { this.v = v; } f83(): number { if (!(isB(this.v))) return this.v.a; else return this.v.b; } }
check("this_pred_nifelse", new M83({ a: 1 }).f83(), new M83({ b: 2 }).f83(), "1 2");
class M84 { v: A | B; constructor(v: A | B) { this.v = v; } f84(): number { return isB(this.v) ? this.v.b : this.v.a; } }
check("this_pred_tern", new M84({ a: 1 }).f84(), new M84({ b: 2 }).f84(), "1 2");
class M85 { v: A | B; constructor(v: A | B) { this.v = v; } f85(): number { return !(isB(this.v)) ? this.v.a : this.v.b; } }
check("this_pred_ntern", new M85({ a: 1 }).f85(), new M85({ b: 2 }).f85(), "1 2");
class M86 { v: A | B; constructor(v: A | B) { this.v = v; } f86(): number { return !(isB(this.v)) || this.v.b > 2 ? 1 : 0; } }
check("this_pred_nor", new M86({ a: 1 }).f86(), new M86({ b: 2 }).f86(), "1 0");
class M87 { v: A | B; constructor(v: A | B) { this.v = v; } f87(): number { return !(isB(this.v)) && this.v.a > 0 ? 1 : 0; } }
check("this_pred_nand", new M87({ a: 1 }).f87(), new M87({ b: 2 }).f87(), "1 0");
class M88 { v: A | B; constructor(v: A | B) { this.v = v; } f88(): number { return isB(this.v) && this.v.b > 2 ? 1 : 0; } }
check("this_pred_and", new M88({ a: 1 }).f88(), new M88({ b: 2 }).f88(), "0 0");
class M89 { v: A | B; constructor(v: A | B) { this.v = v; } f89(): number { if (!!(isB(this.v))) return this.v.b; return this.v.a; } }
check("this_pred_nn", new M89({ a: 1 }).f89(), new M89({ b: 2 }).f89(), "1 2");
class M90 { v: A | B; constructor(v: A | B) { this.v = v; } f90(): number { if (isB(this.v) && this.v.b > 0) return this.v.b; return -1; } }
check("this_pred_andbody", new M90({ a: 1 }).f90(), new M90({ b: 2 }).f90(), "-1 2");
class M91 { v: A | B; constructor(v: A | B) { this.v = v; } f91(): number { if (!(isB(this.v)) && this.v.a > 0) return this.v.a; return -1; } }
check("this_pred_nandbody", new M91({ a: 1 }).f91(), new M91({ b: 2 }).f91(), "1 -1");
class M92 { v: A | B; constructor(v: A | B) { this.v = v; } f92(): number { if (isB(this.v) && isB(this.v)) return this.v.b; else return -2; } }
check("this_pred_both", new M92({ a: 1 }).f92(), new M92({ b: 2 }).f92(), "-2 2");
class M93 { v: A | B; constructor(v: A | B) { this.v = v; } f93(): number { if (!(!(isB(this.v)) || this.v.b > 99)) return this.v.b; return 0; } }
check("this_pred_nornor", new M93({ a: 1 }).f93(), new M93({ b: 2 }).f93(), "0 2");
class M94 { v: A | B; constructor(v: A | B) { this.v = v; } f94(): number { if (!(isB(this.v)) || this.v.b < 0) return -1; return this.v.b; } }
check("this_pred_ororelse", new M94({ a: 1 }).f94(), new M94({ b: 2 }).f94(), "-1 2");
class M95 { v: A | B; constructor(v: A | B) { this.v = v; } f95(): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isB(this.v))) { n += this.v.a; continue; } n += this.v.b; } return n; } }
check("this_pred_loop", new M95({ a: 1 }).f95(), new M95({ b: 2 }).f95(), "2 4");
function f96(h: (A | B)[]): number { if ("b" in h[0]) return h[0].b; else return h[0].a; }
check("elem_in_ifelse", f96([{ a: 1 }]), f96([{ b: 2 }]), "1 2");
function f97(h: (A | B)[]): number { if ("b" in h[0]) { return h[0].b; } return h[0].a; }
check("elem_in_ret", f97([{ a: 1 }]), f97([{ b: 2 }]), "1 2");
function f98(h: (A | B)[]): number { if (!("b" in h[0])) { return h[0].a; } return h[0].b; }
check("elem_in_nret", f98([{ a: 1 }]), f98([{ b: 2 }]), "1 2");
function f99(h: (A | B)[]): number { if (!("b" in h[0])) return h[0].a; else return h[0].b; }
check("elem_in_nifelse", f99([{ a: 1 }]), f99([{ b: 2 }]), "1 2");
function f100(h: (A | B)[]): number { return "b" in h[0] ? h[0].b : h[0].a; }
check("elem_in_tern", f100([{ a: 1 }]), f100([{ b: 2 }]), "1 2");
function f101(h: (A | B)[]): number { return !("b" in h[0]) ? h[0].a : h[0].b; }
check("elem_in_ntern", f101([{ a: 1 }]), f101([{ b: 2 }]), "1 2");
function f102(h: (A | B)[]): number { return !("b" in h[0]) || h[0].b > 2 ? 1 : 0; }
check("elem_in_nor", f102([{ a: 1 }]), f102([{ b: 2 }]), "1 0");
function f103(h: (A | B)[]): number { return !("b" in h[0]) && h[0].a > 0 ? 1 : 0; }
check("elem_in_nand", f103([{ a: 1 }]), f103([{ b: 2 }]), "1 0");
function f104(h: (A | B)[]): number { return "b" in h[0] && h[0].b > 2 ? 1 : 0; }
check("elem_in_and", f104([{ a: 1 }]), f104([{ b: 2 }]), "0 0");
function f105(h: (A | B)[]): number { if (!!("b" in h[0])) return h[0].b; return h[0].a; }
check("elem_in_nn", f105([{ a: 1 }]), f105([{ b: 2 }]), "1 2");
function f106(h: (A | B)[]): number { if ("b" in h[0] && h[0].b > 0) return h[0].b; return -1; }
check("elem_in_andbody", f106([{ a: 1 }]), f106([{ b: 2 }]), "-1 2");
function f107(h: (A | B)[]): number { if (!("b" in h[0]) && h[0].a > 0) return h[0].a; return -1; }
check("elem_in_nandbody", f107([{ a: 1 }]), f107([{ b: 2 }]), "1 -1");
function f108(h: (A | B)[]): number { if ("b" in h[0] && "b" in h[0]) return h[0].b; else return -2; }
check("elem_in_both", f108([{ a: 1 }]), f108([{ b: 2 }]), "-2 2");
function f109(h: (A | B)[]): number { if (!(!("b" in h[0]) || h[0].b > 99)) return h[0].b; return 0; }
check("elem_in_nornor", f109([{ a: 1 }]), f109([{ b: 2 }]), "0 2");
function f110(h: (A | B)[]): number { if (!("b" in h[0]) || h[0].b < 0) return -1; return h[0].b; }
check("elem_in_ororelse", f110([{ a: 1 }]), f110([{ b: 2 }]), "-1 2");
function f111(h: (A | B)[]): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in h[0])) { n += h[0].a; continue; } n += h[0].b; } return n; }
check("elem_in_loop", f111([{ a: 1 }]), f111([{ b: 2 }]), "2 4");
function f112(h: (A | B)[]): number { if (isB(h[0])) return h[0].b; else return h[0].a; }
check("elem_pred_ifelse", f112([{ a: 1 }]), f112([{ b: 2 }]), "1 2");
function f113(h: (A | B)[]): number { if (isB(h[0])) { return h[0].b; } return h[0].a; }
check("elem_pred_ret", f113([{ a: 1 }]), f113([{ b: 2 }]), "1 2");
function f114(h: (A | B)[]): number { if (!(isB(h[0]))) { return h[0].a; } return h[0].b; }
check("elem_pred_nret", f114([{ a: 1 }]), f114([{ b: 2 }]), "1 2");
function f115(h: (A | B)[]): number { if (!(isB(h[0]))) return h[0].a; else return h[0].b; }
check("elem_pred_nifelse", f115([{ a: 1 }]), f115([{ b: 2 }]), "1 2");
function f116(h: (A | B)[]): number { return isB(h[0]) ? h[0].b : h[0].a; }
check("elem_pred_tern", f116([{ a: 1 }]), f116([{ b: 2 }]), "1 2");
function f117(h: (A | B)[]): number { return !(isB(h[0])) ? h[0].a : h[0].b; }
check("elem_pred_ntern", f117([{ a: 1 }]), f117([{ b: 2 }]), "1 2");
function f118(h: (A | B)[]): number { return !(isB(h[0])) || h[0].b > 2 ? 1 : 0; }
check("elem_pred_nor", f118([{ a: 1 }]), f118([{ b: 2 }]), "1 0");
function f119(h: (A | B)[]): number { return !(isB(h[0])) && h[0].a > 0 ? 1 : 0; }
check("elem_pred_nand", f119([{ a: 1 }]), f119([{ b: 2 }]), "1 0");
function f120(h: (A | B)[]): number { return isB(h[0]) && h[0].b > 2 ? 1 : 0; }
check("elem_pred_and", f120([{ a: 1 }]), f120([{ b: 2 }]), "0 0");
function f121(h: (A | B)[]): number { if (!!(isB(h[0]))) return h[0].b; return h[0].a; }
check("elem_pred_nn", f121([{ a: 1 }]), f121([{ b: 2 }]), "1 2");
function f122(h: (A | B)[]): number { if (isB(h[0]) && h[0].b > 0) return h[0].b; return -1; }
check("elem_pred_andbody", f122([{ a: 1 }]), f122([{ b: 2 }]), "-1 2");
function f123(h: (A | B)[]): number { if (!(isB(h[0])) && h[0].a > 0) return h[0].a; return -1; }
check("elem_pred_nandbody", f123([{ a: 1 }]), f123([{ b: 2 }]), "1 -1");
function f124(h: (A | B)[]): number { if (isB(h[0]) && isB(h[0])) return h[0].b; else return -2; }
check("elem_pred_both", f124([{ a: 1 }]), f124([{ b: 2 }]), "-2 2");
function f125(h: (A | B)[]): number { if (!(!(isB(h[0])) || h[0].b > 99)) return h[0].b; return 0; }
check("elem_pred_nornor", f125([{ a: 1 }]), f125([{ b: 2 }]), "0 2");
function f126(h: (A | B)[]): number { if (!(isB(h[0])) || h[0].b < 0) return -1; return h[0].b; }
check("elem_pred_ororelse", f126([{ a: 1 }]), f126([{ b: 2 }]), "-1 2");
function f127(h: (A | B)[]): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isB(h[0]))) { n += h[0].a; continue; } n += h[0].b; } return n; }
check("elem_pred_loop", f127([{ a: 1 }]), f127([{ b: 2 }]), "2 4");

print(failed);
assert(failed == "");
print("done.");
