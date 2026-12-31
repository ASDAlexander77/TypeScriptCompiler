// A swap, or any assignment to `[a, b]`, calls each getter once for each time it is read, and the getter of what is only
// written not at all (#2920). Each line is Node's: the values, then the getters (small) and setters (capital) as they ran.
let log = "";
class P {
    constructor(public a: number, public b: number, public s: string, public t: string) {}
    get x() { log += "x"; return this.a; } set x(v: number) { log += "X"; this.a = v; }
    get y() { log += "y"; return this.b; } set y(v: number) { log += "Y"; this.b = v; }
    get u() { log += "u"; return this.s; } set u(v: string) { log += "U"; this.s = v; }
    get w() { log += "w"; return this.t; } set w(v: string) { log += "W"; this.t = v; }
}
const expected = [
    "numbers 2 1 p q yxXY",
    "texts 1 2 q p wuUW",
    "given numbers 5 6 p q 5XY",
    "given texts 1 2 z1 k tUW",
    "getter and field 2 1 p q xX",
    "field and getter 2 1 p q yY",
    "text getter and field 1 2 q p uU",
    "local and getter 1 9 2 p q xX",
    "text local and getter p 1 2 loc q uU",
    "three 1 1 p q yxXY",
    "three texts 1 2 p p wuUW",
    "chain p 1 2 k1 q U",
    "of elements 1 2 p q xxXX",
    "as a value 2 2 1 p q yxXY",
    "object pattern 1 1 p q xYyX",
    "static 10 1 2 p q hgGH",
    "literal 21 1 2 p q rpPR",
    "through a getter 2 1 2 p q eeee",
];
let shown = 0;
function show(n: string, o: P) {
    const line = `${n} ${o.a} ${o.b} ${o.s} ${o.t} ${log}`;
    if (line != expected[shown]) print("wrong:", line, "not", expected[shown]);
    assert(line == expected[shown], "as Node");
    shown++;
    log = "";
}
function make() { return new P(1, 2, "p", "q"); }
function five() { log += "5"; return 5; }
function text() { log += "t"; return "z" + log.length; }
let o = make(); [o.x, o.y] = [o.y, o.x]; show("numbers", o);
o = make(); [o.u, o.w] = [o.w, o.u]; show("texts", o);
o = make(); [o.x, o.y] = [five(), 6]; show("given numbers", o);
o = make(); [o.u, o.w] = [text(), "k"]; show("given texts", o);
o = make(); [o.x, o.b] = [o.b, o.x]; show("getter and field", o);
o = make(); [o.a, o.y] = [o.y, o.a]; show("field and getter", o);
o = make(); [o.u, o.t] = [o.t, o.u]; show("text getter and field", o);
o = make(); let n = 9; [n, o.x] = [o.x, n]; show("local and getter " + n, o);
o = make(); let m = "loc"; [m, o.u] = [o.u, m]; show("text local and getter " + m, o);
o = make(); [o.x, o.y, o.a] = [o.y, o.a, o.x]; show("three", o);
o = make(); [o.u, o.w, o.s] = [o.w, o.s, o.u]; show("three texts", o);
o = make(); let k = "k1"; [k, o.s, o.u] = [o.s, "new", k]; show("chain " + k, o);
o = make(); const arr = [o, make()]; [arr[0].x, arr[1].x] = [arr[1].x, arr[0].x]; show("of elements", o);
o = make(); const back = ([o.x, o.y] = [o.y, o.x]); show("as a value " + back.length, o);
o = make(); ({ x: o.y, y: o.x } = o); show("object pattern", o);
class Q { static n = 0; static m = 1; static get g() { log += "g"; return Q.n; } static set g(v: number) { log += "G"; Q.n = v; } static get h() { log += "h"; return Q.m; } static set h(v: number) { log += "H"; Q.m = v; } }
[Q.g, Q.h] = [Q.h, Q.g]; show("static " + Q.n + Q.m, make());
const l = { v1: 1, v2: 2, get p() { log += "p"; return this.v1; }, set p(v: number) { log += "P"; this.v1 = v; }, get r() { log += "r"; return this.v2; }, set r(v: number) { log += "R"; this.v2 = v; } };
[l.p, l.r] = [l.r, l.p]; show("literal " + l.v1 + l.v2, make());
class A { d = [1, 2]; private get e() { log += "e"; return this.d; } sw() { [this.e[0], this.e[1]] = [this.e[1], this.e[0]]; return this.d[0]; } }
show("through a getter " + new A().sw(), make());
assert(shown == expected.length, "all");
print("done.");
