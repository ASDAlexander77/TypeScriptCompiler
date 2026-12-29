// A value read out of a variable, then replaced by a later part of the same expression: the expression uses what it read
// (-mm=rc freed it, #2730). A module's variable, a captured one, a local, a field, an element; by a call and by `=`.
let junk: string[] = [];
function mk(n: number): string { return "t" + n + "-" + (n * 7); }
class P { v: number; constructor(v: number) { this.v = v; } }
class H { s = mk(1); setS(): string { this.s = mk(9); junk = [mk(3), mk(4), mk(5)]; return "z"; } }
let gs = "";
let ga: number[] = [];
let go = new P(0);
let log = "";
function setGs(): string { gs = mk(9); junk = [mk(3), mk(4), mk(5)]; return "z"; }
function setGa(): number { ga = [7, 8]; junk = [mk(3), mk(4), mk(5)]; return 1; }
function setGo(): number { go = new P(6); junk = [mk(3), mk(4), mk(5)]; return 1; }
function two(a: string, b: string): string { return a + "/" + b; }
function total(a: number[], b: number): number { let t = b; for (const x of a) t += x; return t; }
function is(value: string, expected: string) { assert(value == expected, value); }
function self(i: number): string { log += "<" + i + ">"; return "r" + i; }
function thrower(i: number): string { gs = mk(4); if (i > 0) throw "o"; return "k"; }

function globals(i: number) {
    gs = mk(1); is(gs + setGs(), "t1-7z");
    gs = mk(1); gs += setGs(); is(gs, "t1-7z");
    gs = mk(1); gs += setGs() + setGs(); is(gs, "t1-7zz");
    gs = mk(1); gs = gs + setGs() + setGs(); is(gs, "t1-7zz");
    gs = mk(1); is(two(gs, setGs()), "t1-7/z");
    gs = mk(1); is(`${gs}:${setGs()}`, "t1-7:z");
    gs = mk(1); assert(gs != setGs(), "compared");
    gs = mk(1); const r = [gs, setGs(), gs]; is(r[0] + r[1] + r[2], "t1-7zt9-63");
    gs = mk(1); const o = { a: gs, b: setGs() }; is(o.a + o.b, "t1-7z");
    gs = mk(1); is((gs || "n") + setGs(), "t1-7z");
    gs = mk(1); is((i > 0 ? gs : "q") + setGs(), i > 0 ? "t1-7z" : "qz");
    gs = mk(1); is(gs + (i > 0 ? setGs() : "n"), i > 0 ? "t1-7z" : "t1-7n");
    gs = mk(1); is(gs + (gs = mk(7)), "t1-7t7-49");
    gs = mk(1); is(two(gs, (gs = mk(7))), "t1-7/t7-49");
    gs = mk(1); const c = gs; gs = mk(i + 20); junk = [mk(3), mk(4)]; is(c, "t1-7");
    ga = [1, 2, 3]; assert(total(ga, setGa()) == 7, "array given");
    ga = [1, 2, 3]; assert(ga[setGa()] == 2, "array indexed");
    go = new P(5); assert(go.v * 10 + setGo() == 51, "object");
    go = new P(5); const was = go; go.v = setGo() + 1; assert(was.v == 2 && go.v == 6, "the object read is written");
    gs = mk(1);
    try { is(gs + thrower(i), "t1-7k"); assert(i == 0, "thrown"); } catch (e) { is(gs, "t4-28"); }
    for (let j = 0; j < 10; j++) { gs += j % 5 == 0 ? setGs() : "a"; }
    is(gs, "t4-28zaaaazaaaa");
}

function locals() {
    let s = mk(1); is(s + (s = mk(7)), "t1-7t7-49"); is(s, "t7-49");
    const r = [s, (s = mk(2)), s]; is(r[0] + r[1] + r[2], "t7-49t2-14t2-14");
    const h = new H(); is(h.s + h.setS(), "t1-7z"); is(h.s + (h.s = mk(7)), "t9-63t7-49");
    h.s = "h"; for (let j = 0; j < 4; j++) h.s += h.setS() + j; is(h.s, "hz0z1z2z3");
    const e = [mk(1), mk(2)]; is(e[0] + (e[0] = mk(7)), "t1-7t7-49");
}

function captured() {
    let s = mk(1);
    const write = () => { s = mk(9); junk = [mk(3), mk(4)]; return "z"; };
    is(s + write(), "t1-7z"); s += write(); is(s, "t9-63z"); is(two(s, write()), "t9-63z/z");
    const inside = () => { is(s + write(), "t9-63z"); s += write(); is(s, "t9-63z"); };
    inside(); s = mk(9); inside();
}

function main() {
    for (let i = 0; i < 3; i++) { globals(i); locals(); captured(); }
    let same = "";
    for (let i = 0; i < 40; i++) { log += self(i); same += "r" + i; }
    is(log, same);
    print("done.");
}
