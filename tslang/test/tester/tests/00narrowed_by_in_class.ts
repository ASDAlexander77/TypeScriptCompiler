// `"b" in v`, and a type predicate, narrow `v` - a variable, a field, an element - also after `!`, in `||` and `&&`, and for a union of classes (#2930)

interface A { a: number } interface B { b: number } interface D { b: number; d: number }
class CA { a = 1.5; } class CB { b = 2.5; } class CC { b = 3.5; c = 4.5; }
class H<T> { v: T; constructor(v: T) { this.v = v; } }
function isB(v: A | B): v is B { return "b" in v; }
function isCB(v: CA | CB): v is CB { return v instanceof CB; }

let failed = "";
function check(name: string, first: number, second: number, expected: string) {
    if (`${first} ${second}` != expected) failed += `${name}: ${first} ${second}, not ${expected}; `;
}

function f0(v: CA | CB): number { if ("b" in v) return v.b; else return v.a; }
check("var_in_ifelse", f0(new CA()), f0(new CB()), "1.5 2.5");
function f1(v: CA | CB): number { if ("b" in v) { return v.b; } return v.a; }
check("var_in_ret", f1(new CA()), f1(new CB()), "1.5 2.5");
function f2(v: CA | CB): number { if (!("b" in v)) { return v.a; } return v.b; }
check("var_in_nret", f2(new CA()), f2(new CB()), "1.5 2.5");
function f3(v: CA | CB): number { if (!("b" in v)) return v.a; else return v.b; }
check("var_in_nifelse", f3(new CA()), f3(new CB()), "1.5 2.5");
function f4(v: CA | CB): number { return "b" in v ? v.b : v.a; }
check("var_in_tern", f4(new CA()), f4(new CB()), "1.5 2.5");
function f5(v: CA | CB): number { return !("b" in v) ? v.a : v.b; }
check("var_in_ntern", f5(new CA()), f5(new CB()), "1.5 2.5");
function f6(v: CA | CB): number { return !("b" in v) || v.b > 2 ? 1 : 0; }
check("var_in_nor", f6(new CA()), f6(new CB()), "1 1");
function f7(v: CA | CB): number { return !("b" in v) && v.a > 0 ? 1 : 0; }
check("var_in_nand", f7(new CA()), f7(new CB()), "1 0");
function f8(v: CA | CB): number { return "b" in v && v.b > 2 ? 1 : 0; }
check("var_in_and", f8(new CA()), f8(new CB()), "0 1");
function f9(v: CA | CB): number { if (!!("b" in v)) return v.b; return v.a; }
check("var_in_nn", f9(new CA()), f9(new CB()), "1.5 2.5");
function f10(v: CA | CB): number { if ("b" in v && v.b > 0) return v.b; return -1; }
check("var_in_andbody", f10(new CA()), f10(new CB()), "-1 2.5");
function f11(v: CA | CB): number { if (!("b" in v) && v.a > 0) return v.a; return -1; }
check("var_in_nandbody", f11(new CA()), f11(new CB()), "1.5 -1");
function f12(v: CA | CB): number { if ("b" in v && "b" in v) return v.b; else return -2; }
check("var_in_both", f12(new CA()), f12(new CB()), "-2 2.5");
function f13(v: CA | CB): number { if (!(!("b" in v) || v.b > 99)) return v.b; return 0; }
check("var_in_nornor", f13(new CA()), f13(new CB()), "0 2.5");
function f14(v: CA | CB): number { if (!("b" in v) || v.b < 0) return -1; return v.b; }
check("var_in_ororelse", f14(new CA()), f14(new CB()), "-1 2.5");
function f15(v: CA | CB): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in v)) { n += v.a; continue; } n += v.b; } return n; }
check("var_in_loop", f15(new CA()), f15(new CB()), "3 5");
function f16(v: CA | CB): number { if (isCB(v)) return v.b; else return v.a; }
check("var_pred_ifelse", f16(new CA()), f16(new CB()), "1.5 2.5");
function f17(v: CA | CB): number { if (isCB(v)) { return v.b; } return v.a; }
check("var_pred_ret", f17(new CA()), f17(new CB()), "1.5 2.5");
function f18(v: CA | CB): number { if (!(isCB(v))) { return v.a; } return v.b; }
check("var_pred_nret", f18(new CA()), f18(new CB()), "1.5 2.5");
function f19(v: CA | CB): number { if (!(isCB(v))) return v.a; else return v.b; }
check("var_pred_nifelse", f19(new CA()), f19(new CB()), "1.5 2.5");
function f20(v: CA | CB): number { return isCB(v) ? v.b : v.a; }
check("var_pred_tern", f20(new CA()), f20(new CB()), "1.5 2.5");
function f21(v: CA | CB): number { return !(isCB(v)) ? v.a : v.b; }
check("var_pred_ntern", f21(new CA()), f21(new CB()), "1.5 2.5");
function f22(v: CA | CB): number { return !(isCB(v)) || v.b > 2 ? 1 : 0; }
check("var_pred_nor", f22(new CA()), f22(new CB()), "1 1");
function f23(v: CA | CB): number { return !(isCB(v)) && v.a > 0 ? 1 : 0; }
check("var_pred_nand", f23(new CA()), f23(new CB()), "1 0");
function f24(v: CA | CB): number { return isCB(v) && v.b > 2 ? 1 : 0; }
check("var_pred_and", f24(new CA()), f24(new CB()), "0 1");
function f25(v: CA | CB): number { if (!!(isCB(v))) return v.b; return v.a; }
check("var_pred_nn", f25(new CA()), f25(new CB()), "1.5 2.5");
function f26(v: CA | CB): number { if (isCB(v) && v.b > 0) return v.b; return -1; }
check("var_pred_andbody", f26(new CA()), f26(new CB()), "-1 2.5");
function f27(v: CA | CB): number { if (!(isCB(v)) && v.a > 0) return v.a; return -1; }
check("var_pred_nandbody", f27(new CA()), f27(new CB()), "1.5 -1");
function f28(v: CA | CB): number { if (isCB(v) && isCB(v)) return v.b; else return -2; }
check("var_pred_both", f28(new CA()), f28(new CB()), "-2 2.5");
function f29(v: CA | CB): number { if (!(!(isCB(v)) || v.b > 99)) return v.b; return 0; }
check("var_pred_nornor", f29(new CA()), f29(new CB()), "0 2.5");
function f30(v: CA | CB): number { if (!(isCB(v)) || v.b < 0) return -1; return v.b; }
check("var_pred_ororelse", f30(new CA()), f30(new CB()), "-1 2.5");
function f31(v: CA | CB): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isCB(v))) { n += v.a; continue; } n += v.b; } return n; }
check("var_pred_loop", f31(new CA()), f31(new CB()), "3 5");
function f32(h: { v: CA | CB }): number { if ("b" in h.v) return h.v.b; else return h.v.a; }
check("field_in_ifelse", f32({ v: new CA() }), f32({ v: new CB() }), "1.5 2.5");
function f33(h: { v: CA | CB }): number { if ("b" in h.v) { return h.v.b; } return h.v.a; }
check("field_in_ret", f33({ v: new CA() }), f33({ v: new CB() }), "1.5 2.5");
function f34(h: { v: CA | CB }): number { if (!("b" in h.v)) { return h.v.a; } return h.v.b; }
check("field_in_nret", f34({ v: new CA() }), f34({ v: new CB() }), "1.5 2.5");
function f35(h: { v: CA | CB }): number { if (!("b" in h.v)) return h.v.a; else return h.v.b; }
check("field_in_nifelse", f35({ v: new CA() }), f35({ v: new CB() }), "1.5 2.5");
function f36(h: { v: CA | CB }): number { return "b" in h.v ? h.v.b : h.v.a; }
check("field_in_tern", f36({ v: new CA() }), f36({ v: new CB() }), "1.5 2.5");
function f37(h: { v: CA | CB }): number { return !("b" in h.v) ? h.v.a : h.v.b; }
check("field_in_ntern", f37({ v: new CA() }), f37({ v: new CB() }), "1.5 2.5");
function f38(h: { v: CA | CB }): number { return !("b" in h.v) || h.v.b > 2 ? 1 : 0; }
check("field_in_nor", f38({ v: new CA() }), f38({ v: new CB() }), "1 1");
function f39(h: { v: CA | CB }): number { return !("b" in h.v) && h.v.a > 0 ? 1 : 0; }
check("field_in_nand", f39({ v: new CA() }), f39({ v: new CB() }), "1 0");
function f40(h: { v: CA | CB }): number { return "b" in h.v && h.v.b > 2 ? 1 : 0; }
check("field_in_and", f40({ v: new CA() }), f40({ v: new CB() }), "0 1");
function f41(h: { v: CA | CB }): number { if (!!("b" in h.v)) return h.v.b; return h.v.a; }
check("field_in_nn", f41({ v: new CA() }), f41({ v: new CB() }), "1.5 2.5");
function f42(h: { v: CA | CB }): number { if ("b" in h.v && h.v.b > 0) return h.v.b; return -1; }
check("field_in_andbody", f42({ v: new CA() }), f42({ v: new CB() }), "-1 2.5");
function f43(h: { v: CA | CB }): number { if (!("b" in h.v) && h.v.a > 0) return h.v.a; return -1; }
check("field_in_nandbody", f43({ v: new CA() }), f43({ v: new CB() }), "1.5 -1");
function f44(h: { v: CA | CB }): number { if ("b" in h.v && "b" in h.v) return h.v.b; else return -2; }
check("field_in_both", f44({ v: new CA() }), f44({ v: new CB() }), "-2 2.5");
function f45(h: { v: CA | CB }): number { if (!(!("b" in h.v) || h.v.b > 99)) return h.v.b; return 0; }
check("field_in_nornor", f45({ v: new CA() }), f45({ v: new CB() }), "0 2.5");
function f46(h: { v: CA | CB }): number { if (!("b" in h.v) || h.v.b < 0) return -1; return h.v.b; }
check("field_in_ororelse", f46({ v: new CA() }), f46({ v: new CB() }), "-1 2.5");
function f47(h: { v: CA | CB }): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in h.v)) { n += h.v.a; continue; } n += h.v.b; } return n; }
check("field_in_loop", f47({ v: new CA() }), f47({ v: new CB() }), "3 5");
function f48(h: { v: CA | CB }): number { if (isCB(h.v)) return h.v.b; else return h.v.a; }
check("field_pred_ifelse", f48({ v: new CA() }), f48({ v: new CB() }), "1.5 2.5");
function f49(h: { v: CA | CB }): number { if (isCB(h.v)) { return h.v.b; } return h.v.a; }
check("field_pred_ret", f49({ v: new CA() }), f49({ v: new CB() }), "1.5 2.5");
function f50(h: { v: CA | CB }): number { if (!(isCB(h.v))) { return h.v.a; } return h.v.b; }
check("field_pred_nret", f50({ v: new CA() }), f50({ v: new CB() }), "1.5 2.5");
function f51(h: { v: CA | CB }): number { if (!(isCB(h.v))) return h.v.a; else return h.v.b; }
check("field_pred_nifelse", f51({ v: new CA() }), f51({ v: new CB() }), "1.5 2.5");
function f52(h: { v: CA | CB }): number { return isCB(h.v) ? h.v.b : h.v.a; }
check("field_pred_tern", f52({ v: new CA() }), f52({ v: new CB() }), "1.5 2.5");
function f53(h: { v: CA | CB }): number { return !(isCB(h.v)) ? h.v.a : h.v.b; }
check("field_pred_ntern", f53({ v: new CA() }), f53({ v: new CB() }), "1.5 2.5");
function f54(h: { v: CA | CB }): number { return !(isCB(h.v)) || h.v.b > 2 ? 1 : 0; }
check("field_pred_nor", f54({ v: new CA() }), f54({ v: new CB() }), "1 1");
function f55(h: { v: CA | CB }): number { return !(isCB(h.v)) && h.v.a > 0 ? 1 : 0; }
check("field_pred_nand", f55({ v: new CA() }), f55({ v: new CB() }), "1 0");
function f56(h: { v: CA | CB }): number { return isCB(h.v) && h.v.b > 2 ? 1 : 0; }
check("field_pred_and", f56({ v: new CA() }), f56({ v: new CB() }), "0 1");
function f57(h: { v: CA | CB }): number { if (!!(isCB(h.v))) return h.v.b; return h.v.a; }
check("field_pred_nn", f57({ v: new CA() }), f57({ v: new CB() }), "1.5 2.5");
function f58(h: { v: CA | CB }): number { if (isCB(h.v) && h.v.b > 0) return h.v.b; return -1; }
check("field_pred_andbody", f58({ v: new CA() }), f58({ v: new CB() }), "-1 2.5");
function f59(h: { v: CA | CB }): number { if (!(isCB(h.v)) && h.v.a > 0) return h.v.a; return -1; }
check("field_pred_nandbody", f59({ v: new CA() }), f59({ v: new CB() }), "1.5 -1");
function f60(h: { v: CA | CB }): number { if (isCB(h.v) && isCB(h.v)) return h.v.b; else return -2; }
check("field_pred_both", f60({ v: new CA() }), f60({ v: new CB() }), "-2 2.5");
function f61(h: { v: CA | CB }): number { if (!(!(isCB(h.v)) || h.v.b > 99)) return h.v.b; return 0; }
check("field_pred_nornor", f61({ v: new CA() }), f61({ v: new CB() }), "0 2.5");
function f62(h: { v: CA | CB }): number { if (!(isCB(h.v)) || h.v.b < 0) return -1; return h.v.b; }
check("field_pred_ororelse", f62({ v: new CA() }), f62({ v: new CB() }), "-1 2.5");
function f63(h: { v: CA | CB }): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isCB(h.v))) { n += h.v.a; continue; } n += h.v.b; } return n; }
check("field_pred_loop", f63({ v: new CA() }), f63({ v: new CB() }), "3 5");
class M64 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f64(): number { if ("b" in this.v) return this.v.b; else return this.v.a; } }
check("this_in_ifelse", new M64(new CA()).f64(), new M64(new CB()).f64(), "1.5 2.5");
class M65 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f65(): number { if ("b" in this.v) { return this.v.b; } return this.v.a; } }
check("this_in_ret", new M65(new CA()).f65(), new M65(new CB()).f65(), "1.5 2.5");
class M66 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f66(): number { if (!("b" in this.v)) { return this.v.a; } return this.v.b; } }
check("this_in_nret", new M66(new CA()).f66(), new M66(new CB()).f66(), "1.5 2.5");
class M67 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f67(): number { if (!("b" in this.v)) return this.v.a; else return this.v.b; } }
check("this_in_nifelse", new M67(new CA()).f67(), new M67(new CB()).f67(), "1.5 2.5");
class M68 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f68(): number { return "b" in this.v ? this.v.b : this.v.a; } }
check("this_in_tern", new M68(new CA()).f68(), new M68(new CB()).f68(), "1.5 2.5");
class M69 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f69(): number { return !("b" in this.v) ? this.v.a : this.v.b; } }
check("this_in_ntern", new M69(new CA()).f69(), new M69(new CB()).f69(), "1.5 2.5");
class M70 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f70(): number { return !("b" in this.v) || this.v.b > 2 ? 1 : 0; } }
check("this_in_nor", new M70(new CA()).f70(), new M70(new CB()).f70(), "1 1");
class M71 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f71(): number { return !("b" in this.v) && this.v.a > 0 ? 1 : 0; } }
check("this_in_nand", new M71(new CA()).f71(), new M71(new CB()).f71(), "1 0");
class M72 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f72(): number { return "b" in this.v && this.v.b > 2 ? 1 : 0; } }
check("this_in_and", new M72(new CA()).f72(), new M72(new CB()).f72(), "0 1");
class M73 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f73(): number { if (!!("b" in this.v)) return this.v.b; return this.v.a; } }
check("this_in_nn", new M73(new CA()).f73(), new M73(new CB()).f73(), "1.5 2.5");
class M74 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f74(): number { if ("b" in this.v && this.v.b > 0) return this.v.b; return -1; } }
check("this_in_andbody", new M74(new CA()).f74(), new M74(new CB()).f74(), "-1 2.5");
class M75 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f75(): number { if (!("b" in this.v) && this.v.a > 0) return this.v.a; return -1; } }
check("this_in_nandbody", new M75(new CA()).f75(), new M75(new CB()).f75(), "1.5 -1");
class M76 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f76(): number { if ("b" in this.v && "b" in this.v) return this.v.b; else return -2; } }
check("this_in_both", new M76(new CA()).f76(), new M76(new CB()).f76(), "-2 2.5");
class M77 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f77(): number { if (!(!("b" in this.v) || this.v.b > 99)) return this.v.b; return 0; } }
check("this_in_nornor", new M77(new CA()).f77(), new M77(new CB()).f77(), "0 2.5");
class M78 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f78(): number { if (!("b" in this.v) || this.v.b < 0) return -1; return this.v.b; } }
check("this_in_ororelse", new M78(new CA()).f78(), new M78(new CB()).f78(), "-1 2.5");
class M79 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f79(): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in this.v)) { n += this.v.a; continue; } n += this.v.b; } return n; } }
check("this_in_loop", new M79(new CA()).f79(), new M79(new CB()).f79(), "3 5");
class M80 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f80(): number { if (isCB(this.v)) return this.v.b; else return this.v.a; } }
check("this_pred_ifelse", new M80(new CA()).f80(), new M80(new CB()).f80(), "1.5 2.5");
class M81 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f81(): number { if (isCB(this.v)) { return this.v.b; } return this.v.a; } }
check("this_pred_ret", new M81(new CA()).f81(), new M81(new CB()).f81(), "1.5 2.5");
class M82 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f82(): number { if (!(isCB(this.v))) { return this.v.a; } return this.v.b; } }
check("this_pred_nret", new M82(new CA()).f82(), new M82(new CB()).f82(), "1.5 2.5");
class M83 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f83(): number { if (!(isCB(this.v))) return this.v.a; else return this.v.b; } }
check("this_pred_nifelse", new M83(new CA()).f83(), new M83(new CB()).f83(), "1.5 2.5");
class M84 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f84(): number { return isCB(this.v) ? this.v.b : this.v.a; } }
check("this_pred_tern", new M84(new CA()).f84(), new M84(new CB()).f84(), "1.5 2.5");
class M85 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f85(): number { return !(isCB(this.v)) ? this.v.a : this.v.b; } }
check("this_pred_ntern", new M85(new CA()).f85(), new M85(new CB()).f85(), "1.5 2.5");
class M86 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f86(): number { return !(isCB(this.v)) || this.v.b > 2 ? 1 : 0; } }
check("this_pred_nor", new M86(new CA()).f86(), new M86(new CB()).f86(), "1 1");
class M87 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f87(): number { return !(isCB(this.v)) && this.v.a > 0 ? 1 : 0; } }
check("this_pred_nand", new M87(new CA()).f87(), new M87(new CB()).f87(), "1 0");
class M88 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f88(): number { return isCB(this.v) && this.v.b > 2 ? 1 : 0; } }
check("this_pred_and", new M88(new CA()).f88(), new M88(new CB()).f88(), "0 1");
class M89 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f89(): number { if (!!(isCB(this.v))) return this.v.b; return this.v.a; } }
check("this_pred_nn", new M89(new CA()).f89(), new M89(new CB()).f89(), "1.5 2.5");
class M90 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f90(): number { if (isCB(this.v) && this.v.b > 0) return this.v.b; return -1; } }
check("this_pred_andbody", new M90(new CA()).f90(), new M90(new CB()).f90(), "-1 2.5");
class M91 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f91(): number { if (!(isCB(this.v)) && this.v.a > 0) return this.v.a; return -1; } }
check("this_pred_nandbody", new M91(new CA()).f91(), new M91(new CB()).f91(), "1.5 -1");
class M92 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f92(): number { if (isCB(this.v) && isCB(this.v)) return this.v.b; else return -2; } }
check("this_pred_both", new M92(new CA()).f92(), new M92(new CB()).f92(), "-2 2.5");
class M93 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f93(): number { if (!(!(isCB(this.v)) || this.v.b > 99)) return this.v.b; return 0; } }
check("this_pred_nornor", new M93(new CA()).f93(), new M93(new CB()).f93(), "0 2.5");
class M94 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f94(): number { if (!(isCB(this.v)) || this.v.b < 0) return -1; return this.v.b; } }
check("this_pred_ororelse", new M94(new CA()).f94(), new M94(new CB()).f94(), "-1 2.5");
class M95 { v: CA | CB; constructor(v: CA | CB) { this.v = v; } f95(): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isCB(this.v))) { n += this.v.a; continue; } n += this.v.b; } return n; } }
check("this_pred_loop", new M95(new CA()).f95(), new M95(new CB()).f95(), "3 5");
function f96(h: (CA | CB)[]): number { if ("b" in h[0]) return h[0].b; else return h[0].a; }
check("elem_in_ifelse", f96([new CA()]), f96([new CB()]), "1.5 2.5");
function f97(h: (CA | CB)[]): number { if ("b" in h[0]) { return h[0].b; } return h[0].a; }
check("elem_in_ret", f97([new CA()]), f97([new CB()]), "1.5 2.5");
function f98(h: (CA | CB)[]): number { if (!("b" in h[0])) { return h[0].a; } return h[0].b; }
check("elem_in_nret", f98([new CA()]), f98([new CB()]), "1.5 2.5");
function f99(h: (CA | CB)[]): number { if (!("b" in h[0])) return h[0].a; else return h[0].b; }
check("elem_in_nifelse", f99([new CA()]), f99([new CB()]), "1.5 2.5");
function f100(h: (CA | CB)[]): number { return "b" in h[0] ? h[0].b : h[0].a; }
check("elem_in_tern", f100([new CA()]), f100([new CB()]), "1.5 2.5");
function f101(h: (CA | CB)[]): number { return !("b" in h[0]) ? h[0].a : h[0].b; }
check("elem_in_ntern", f101([new CA()]), f101([new CB()]), "1.5 2.5");
function f102(h: (CA | CB)[]): number { return !("b" in h[0]) || h[0].b > 2 ? 1 : 0; }
check("elem_in_nor", f102([new CA()]), f102([new CB()]), "1 1");
function f103(h: (CA | CB)[]): number { return !("b" in h[0]) && h[0].a > 0 ? 1 : 0; }
check("elem_in_nand", f103([new CA()]), f103([new CB()]), "1 0");
function f104(h: (CA | CB)[]): number { return "b" in h[0] && h[0].b > 2 ? 1 : 0; }
check("elem_in_and", f104([new CA()]), f104([new CB()]), "0 1");
function f105(h: (CA | CB)[]): number { if (!!("b" in h[0])) return h[0].b; return h[0].a; }
check("elem_in_nn", f105([new CA()]), f105([new CB()]), "1.5 2.5");
function f106(h: (CA | CB)[]): number { if ("b" in h[0] && h[0].b > 0) return h[0].b; return -1; }
check("elem_in_andbody", f106([new CA()]), f106([new CB()]), "-1 2.5");
function f107(h: (CA | CB)[]): number { if (!("b" in h[0]) && h[0].a > 0) return h[0].a; return -1; }
check("elem_in_nandbody", f107([new CA()]), f107([new CB()]), "1.5 -1");
function f108(h: (CA | CB)[]): number { if ("b" in h[0] && "b" in h[0]) return h[0].b; else return -2; }
check("elem_in_both", f108([new CA()]), f108([new CB()]), "-2 2.5");
function f109(h: (CA | CB)[]): number { if (!(!("b" in h[0]) || h[0].b > 99)) return h[0].b; return 0; }
check("elem_in_nornor", f109([new CA()]), f109([new CB()]), "0 2.5");
function f110(h: (CA | CB)[]): number { if (!("b" in h[0]) || h[0].b < 0) return -1; return h[0].b; }
check("elem_in_ororelse", f110([new CA()]), f110([new CB()]), "-1 2.5");
function f111(h: (CA | CB)[]): number { let n = 0; for (let i = 0; i < 2; i++) { if (!("b" in h[0])) { n += h[0].a; continue; } n += h[0].b; } return n; }
check("elem_in_loop", f111([new CA()]), f111([new CB()]), "3 5");
function f112(h: (CA | CB)[]): number { if (isCB(h[0])) return h[0].b; else return h[0].a; }
check("elem_pred_ifelse", f112([new CA()]), f112([new CB()]), "1.5 2.5");
function f113(h: (CA | CB)[]): number { if (isCB(h[0])) { return h[0].b; } return h[0].a; }
check("elem_pred_ret", f113([new CA()]), f113([new CB()]), "1.5 2.5");
function f114(h: (CA | CB)[]): number { if (!(isCB(h[0]))) { return h[0].a; } return h[0].b; }
check("elem_pred_nret", f114([new CA()]), f114([new CB()]), "1.5 2.5");
function f115(h: (CA | CB)[]): number { if (!(isCB(h[0]))) return h[0].a; else return h[0].b; }
check("elem_pred_nifelse", f115([new CA()]), f115([new CB()]), "1.5 2.5");
function f116(h: (CA | CB)[]): number { return isCB(h[0]) ? h[0].b : h[0].a; }
check("elem_pred_tern", f116([new CA()]), f116([new CB()]), "1.5 2.5");
function f117(h: (CA | CB)[]): number { return !(isCB(h[0])) ? h[0].a : h[0].b; }
check("elem_pred_ntern", f117([new CA()]), f117([new CB()]), "1.5 2.5");
function f118(h: (CA | CB)[]): number { return !(isCB(h[0])) || h[0].b > 2 ? 1 : 0; }
check("elem_pred_nor", f118([new CA()]), f118([new CB()]), "1 1");
function f119(h: (CA | CB)[]): number { return !(isCB(h[0])) && h[0].a > 0 ? 1 : 0; }
check("elem_pred_nand", f119([new CA()]), f119([new CB()]), "1 0");
function f120(h: (CA | CB)[]): number { return isCB(h[0]) && h[0].b > 2 ? 1 : 0; }
check("elem_pred_and", f120([new CA()]), f120([new CB()]), "0 1");
function f121(h: (CA | CB)[]): number { if (!!(isCB(h[0]))) return h[0].b; return h[0].a; }
check("elem_pred_nn", f121([new CA()]), f121([new CB()]), "1.5 2.5");
function f122(h: (CA | CB)[]): number { if (isCB(h[0]) && h[0].b > 0) return h[0].b; return -1; }
check("elem_pred_andbody", f122([new CA()]), f122([new CB()]), "-1 2.5");
function f123(h: (CA | CB)[]): number { if (!(isCB(h[0])) && h[0].a > 0) return h[0].a; return -1; }
check("elem_pred_nandbody", f123([new CA()]), f123([new CB()]), "1.5 -1");
function f124(h: (CA | CB)[]): number { if (isCB(h[0]) && isCB(h[0])) return h[0].b; else return -2; }
check("elem_pred_both", f124([new CA()]), f124([new CB()]), "-2 2.5");
function f125(h: (CA | CB)[]): number { if (!(!(isCB(h[0])) || h[0].b > 99)) return h[0].b; return 0; }
check("elem_pred_nornor", f125([new CA()]), f125([new CB()]), "0 2.5");
function f126(h: (CA | CB)[]): number { if (!(isCB(h[0])) || h[0].b < 0) return -1; return h[0].b; }
check("elem_pred_ororelse", f126([new CA()]), f126([new CB()]), "-1 2.5");
function f127(h: (CA | CB)[]): number { let n = 0; for (let i = 0; i < 2; i++) { if (!(isCB(h[0]))) { n += h[0].a; continue; } n += h[0].b; } return n; }
check("elem_pred_loop", f127([new CA()]), f127([new CB()]), "3 5");

print(failed);
assert(failed == "");
print("done.");
