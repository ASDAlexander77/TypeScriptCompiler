// a const made of a variable that is given another value later: a closure reads the const's, whatever the type (#3060)
type T1 = number; const show1 = (v: T1) => String(v); const A1 = (): T1 => (1); const B1 = (): T1 => (2); const run1 = (f: () => void) => f();
function local1() { let s: T1 = A1(); const p = s; s = B1(); run1(() => console.log("local", show1(p), show1(s))); }
function outer1() { let s: T1 = A1(); const go = () => { const p = s; s = B1(); run1(() => console.log("outer", show1(p), show1(s))); }; go(); }
function param1(s: T1) { const p = s; s = B1(); run1(() => console.log("param", show1(p), show1(s))); }
function gen1<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run1(() => console.log("generic", sh(p), sh(s))); } }; }
let G1: T1 = A1(); function glob1() { const p = G1; G1 = B1(); run1(() => console.log("global", show1(p), show1(G1))); }
class C1 { v: T1 = A1(); m() { const p = this.v; this.v = B1(); run1(() => console.log("field", show1(p), show1(this.v))); } }
function elem1() { const x: T1[] = [A1()]; const p = x[0]; x[0] = B1(); run1(() => console.log("element", show1(p), show1(x[0]))); }
function late1() { let s: T1 = A1(); const p = s; const f = () => show1(p); s = B1(); console.log("late", f(), show1(s)); }
function loop1() { const fs: (() => string)[] = []; let s: T1 = A1(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show1(p)); s = B1(); } console.log("loop", fs.map((f) => f()).join()); }
function* it1() { let s: T1 = A1(); const p = s; s = B1(); yield show1(p); const f = () => show1(p) + show1(s); yield f(); }
local1(); outer1(); param1(A1()); gen1<T1>(A1(), B1(), show1).go(); glob1(); new C1().m(); elem1(); late1(); loop1(); console.log([...it1()].join(" "));
type T2 = string; const show2 = (v: T2) => String(v); const A2 = (): T2 => ('a'); const B2 = (): T2 => ('b'); const run2 = (f: () => void) => f();
function local2() { let s: T2 = A2(); const p = s; s = B2(); run2(() => console.log("local", show2(p), show2(s))); }
function outer2() { let s: T2 = A2(); const go = () => { const p = s; s = B2(); run2(() => console.log("outer", show2(p), show2(s))); }; go(); }
function param2(s: T2) { const p = s; s = B2(); run2(() => console.log("param", show2(p), show2(s))); }
function gen2<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run2(() => console.log("generic", sh(p), sh(s))); } }; }
let G2: T2 = A2(); function glob2() { const p = G2; G2 = B2(); run2(() => console.log("global", show2(p), show2(G2))); }
class C2 { v: T2 = A2(); m() { const p = this.v; this.v = B2(); run2(() => console.log("field", show2(p), show2(this.v))); } }
function elem2() { const x: T2[] = [A2()]; const p = x[0]; x[0] = B2(); run2(() => console.log("element", show2(p), show2(x[0]))); }
function late2() { let s: T2 = A2(); const p = s; const f = () => show2(p); s = B2(); console.log("late", f(), show2(s)); }
function loop2() { const fs: (() => string)[] = []; let s: T2 = A2(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show2(p)); s = B2(); } console.log("loop", fs.map((f) => f()).join()); }
function* it2() { let s: T2 = A2(); const p = s; s = B2(); yield show2(p); const f = () => show2(p) + show2(s); yield f(); }
local2(); outer2(); param2(A2()); gen2<T2>(A2(), B2(), show2).go(); glob2(); new C2().m(); elem2(); late2(); loop2(); console.log([...it2()].join(" "));
type T3 = { n: number }; const show3 = (v: T3) => JSON.stringify(v); const A3 = (): T3 => ({ n: 1 }); const B3 = (): T3 => ({ n: 2 }); const run3 = (f: () => void) => f();
function local3() { let s: T3 = A3(); const p = s; s = B3(); run3(() => console.log("local", show3(p), show3(s))); }
function outer3() { let s: T3 = A3(); const go = () => { const p = s; s = B3(); run3(() => console.log("outer", show3(p), show3(s))); }; go(); }
function param3(s: T3) { const p = s; s = B3(); run3(() => console.log("param", show3(p), show3(s))); }
function gen3<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run3(() => console.log("generic", sh(p), sh(s))); } }; }
let G3: T3 = A3(); function glob3() { const p = G3; G3 = B3(); run3(() => console.log("global", show3(p), show3(G3))); }
class C3 { v: T3 = A3(); m() { const p = this.v; this.v = B3(); run3(() => console.log("field", show3(p), show3(this.v))); } }
function elem3() { const x: T3[] = [A3()]; const p = x[0]; x[0] = B3(); run3(() => console.log("element", show3(p), show3(x[0]))); }
function late3() { let s: T3 = A3(); const p = s; const f = () => show3(p); s = B3(); console.log("late", f(), show3(s)); }
function loop3() { const fs: (() => string)[] = []; let s: T3 = A3(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show3(p)); s = B3(); } console.log("loop", fs.map((f) => f()).join()); }
function* it3() { let s: T3 = A3(); const p = s; s = B3(); yield show3(p); const f = () => show3(p) + show3(s); yield f(); }
local3(); outer3(); param3(A3()); gen3<T3>(A3(), B3(), show3).go(); glob3(); new C3().m(); elem3(); late3(); loop3(); console.log([...it3()].join(" "));
type T4 = number[]; const show4 = (v: T4) => JSON.stringify(v); const A4 = (): T4 => ([1]); const B4 = (): T4 => ([2]); const run4 = (f: () => void) => f();
function local4() { let s: T4 = A4(); const p = s; s = B4(); run4(() => console.log("local", show4(p), show4(s))); }
function outer4() { let s: T4 = A4(); const go = () => { const p = s; s = B4(); run4(() => console.log("outer", show4(p), show4(s))); }; go(); }
function param4(s: T4) { const p = s; s = B4(); run4(() => console.log("param", show4(p), show4(s))); }
function gen4<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run4(() => console.log("generic", sh(p), sh(s))); } }; }
let G4: T4 = A4(); function glob4() { const p = G4; G4 = B4(); run4(() => console.log("global", show4(p), show4(G4))); }
class C4 { v: T4 = A4(); m() { const p = this.v; this.v = B4(); run4(() => console.log("field", show4(p), show4(this.v))); } }
function elem4() { const x: T4[] = [A4()]; const p = x[0]; x[0] = B4(); run4(() => console.log("element", show4(p), show4(x[0]))); }
function late4() { let s: T4 = A4(); const p = s; const f = () => show4(p); s = B4(); console.log("late", f(), show4(s)); }
function loop4() { const fs: (() => string)[] = []; let s: T4 = A4(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show4(p)); s = B4(); } console.log("loop", fs.map((f) => f()).join()); }
function* it4() { let s: T4 = A4(); const p = s; s = B4(); yield show4(p); const f = () => show4(p) + show4(s); yield f(); }
local4(); outer4(); param4(A4()); gen4<T4>(A4(), B4(), show4).go(); glob4(); new C4().m(); elem4(); late4(); loop4(); console.log([...it4()].join(" "));
type T5 = [number, string]; const show5 = (v: T5) => JSON.stringify(v); const A5 = (): T5 => ([1, 'x']); const B5 = (): T5 => ([2, 'y']); const run5 = (f: () => void) => f();
function local5() { let s: T5 = A5(); const p = s; s = B5(); run5(() => console.log("local", show5(p), show5(s))); }
function outer5() { let s: T5 = A5(); const go = () => { const p = s; s = B5(); run5(() => console.log("outer", show5(p), show5(s))); }; go(); }
function param5(s: T5) { const p = s; s = B5(); run5(() => console.log("param", show5(p), show5(s))); }
function gen5<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run5(() => console.log("generic", sh(p), sh(s))); } }; }
let G5: T5 = A5(); function glob5() { const p = G5; G5 = B5(); run5(() => console.log("global", show5(p), show5(G5))); }
class C5 { v: T5 = A5(); m() { const p = this.v; this.v = B5(); run5(() => console.log("field", show5(p), show5(this.v))); } }
function elem5() { const x: T5[] = [A5()]; const p = x[0]; x[0] = B5(); run5(() => console.log("element", show5(p), show5(x[0]))); }
function late5() { let s: T5 = A5(); const p = s; const f = () => show5(p); s = B5(); console.log("late", f(), show5(s)); }
function loop5() { const fs: (() => string)[] = []; let s: T5 = A5(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show5(p)); s = B5(); } console.log("loop", fs.map((f) => f()).join()); }
function* it5() { let s: T5 = A5(); const p = s; s = B5(); yield show5(p); const f = () => show5(p) + show5(s); yield f(); }
local5(); outer5(); param5(A5()); gen5<T5>(A5(), B5(), show5).go(); glob5(); new C5().m(); elem5(); late5(); loop5(); console.log([...it5()].join(" "));
type T6 = number | string; const show6 = (v: T6) => String(v); const A6 = (): T6 => (1); const B6 = (): T6 => ('z'); const run6 = (f: () => void) => f();
function local6() { let s: T6 = A6(); const p = s; s = B6(); run6(() => console.log("local", show6(p), show6(s))); }
function outer6() { let s: T6 = A6(); const go = () => { const p = s; s = B6(); run6(() => console.log("outer", show6(p), show6(s))); }; go(); }
function param6(s: T6) { const p = s; s = B6(); run6(() => console.log("param", show6(p), show6(s))); }
function gen6<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run6(() => console.log("generic", sh(p), sh(s))); } }; }
let G6: T6 = A6(); function glob6() { const p = G6; G6 = B6(); run6(() => console.log("global", show6(p), show6(G6))); }
class C6 { v: T6 = A6(); m() { const p = this.v; this.v = B6(); run6(() => console.log("field", show6(p), show6(this.v))); } }
function elem6() { const x: T6[] = [A6()]; const p = x[0]; x[0] = B6(); run6(() => console.log("element", show6(p), show6(x[0]))); }
function late6() { let s: T6 = A6(); const p = s; const f = () => show6(p); s = B6(); console.log("late", f(), show6(s)); }
function loop6() { const fs: (() => string)[] = []; let s: T6 = A6(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show6(p)); s = B6(); } console.log("loop", fs.map((f) => f()).join()); }
function* it6() { let s: T6 = A6(); const p = s; s = B6(); yield show6(p); const f = () => show6(p) + show6(s); yield f(); }
local6(); outer6(); param6(A6()); gen6<T6>(A6(), B6(), show6).go(); glob6(); new C6().m(); elem6(); late6(); loop6(); console.log([...it6()].join(" "));
type T7 = boolean; const show7 = (v: T7) => String(v); const A7 = (): T7 => (true); const B7 = (): T7 => (false); const run7 = (f: () => void) => f();
function local7() { let s: T7 = A7(); const p = s; s = B7(); run7(() => console.log("local", show7(p), show7(s))); }
function outer7() { let s: T7 = A7(); const go = () => { const p = s; s = B7(); run7(() => console.log("outer", show7(p), show7(s))); }; go(); }
function param7(s: T7) { const p = s; s = B7(); run7(() => console.log("param", show7(p), show7(s))); }
function gen7<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run7(() => console.log("generic", sh(p), sh(s))); } }; }
let G7: T7 = A7(); function glob7() { const p = G7; G7 = B7(); run7(() => console.log("global", show7(p), show7(G7))); }
class C7 { v: T7 = A7(); m() { const p = this.v; this.v = B7(); run7(() => console.log("field", show7(p), show7(this.v))); } }
function elem7() { const x: T7[] = [A7()]; const p = x[0]; x[0] = B7(); run7(() => console.log("element", show7(p), show7(x[0]))); }
function late7() { let s: T7 = A7(); const p = s; const f = () => show7(p); s = B7(); console.log("late", f(), show7(s)); }
function loop7() { const fs: (() => string)[] = []; let s: T7 = A7(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show7(p)); s = B7(); } console.log("loop", fs.map((f) => f()).join()); }
function* it7() { let s: T7 = A7(); const p = s; s = B7(); yield show7(p); const f = () => show7(p) + show7(s); yield f(); }
local7(); outer7(); param7(A7()); gen7<T7>(A7(), B7(), show7).go(); glob7(); new C7().m(); elem7(); late7(); loop7(); console.log([...it7()].join(" "));
type T8 = (() => number); const show8 = (v: T8) => String(v()); const A8 = (): T8 => (() => 1); const B8 = (): T8 => (() => 2); const run8 = (f: () => void) => f();
function local8() { let s: T8 = A8(); const p = s; s = B8(); run8(() => console.log("local", show8(p), show8(s))); }
function outer8() { let s: T8 = A8(); const go = () => { const p = s; s = B8(); run8(() => console.log("outer", show8(p), show8(s))); }; go(); }
function param8(s: T8) { const p = s; s = B8(); run8(() => console.log("param", show8(p), show8(s))); }
function gen8<S>(a: S, b: S, sh: (s: S) => string) { let s = a; return { go() { const p = s; s = b; run8(() => console.log("generic", sh(p), sh(s))); } }; }
let G8: T8 = A8(); function glob8() { const p = G8; G8 = B8(); run8(() => console.log("global", show8(p), show8(G8))); }
class C8 { v: T8 = A8(); m() { const p = this.v; this.v = B8(); run8(() => console.log("field", show8(p), show8(this.v))); } }
function elem8() { const x: T8[] = [A8()]; const p = x[0]; x[0] = B8(); run8(() => console.log("element", show8(p), show8(x[0]))); }
function late8() { let s: T8 = A8(); const p = s; const f = () => show8(p); s = B8(); console.log("late", f(), show8(s)); }
function loop8() { const fs: (() => string)[] = []; let s: T8 = A8(); for (let i = 0; i < 2; i++) { const p = s; fs.push(() => show8(p)); s = B8(); } console.log("loop", fs.map((f) => f()).join()); }
function* it8() { let s: T8 = A8(); const p = s; s = B8(); yield show8(p); const f = () => show8(p) + show8(s); yield f(); }
local8(); outer8(); param8(A8()); gen8<T8>(A8(), B8(), show8).go(); glob8(); new C8().m(); elem8(); late8(); loop8(); console.log([...it8()].join(" "));
console.log("done.");
