// A method of a union of shapes, called: the function of the shape the value holds, its result the union of theirs (#2707, #2713),
// and an object given as the interface its class implements (#2712)
type S = { run: (x: number) => string } | { run: () => number } | { run: () => void, k: number };
let calls = 0;
let failed = 0;
let log = "";
function arg() { calls++; return 4; }
function check(name: string, value: string, expected: string) {
    if (value != expected) { print("failed", name, value, expected); failed++; }
}

function shown(o: S) { const r = o.run(arg()); return r === undefined ? "undef" : r + "!"; }
function dropped(o: S) { o.run(arg()); }

type V = { log: (s: string) => void } | { log: (s: string) => void, x: number };
function twice(o: V) { o.log("a"); o.log("b"); }

interface A { go(): string; }
interface B { go(): number; b: number; }
interface C extends B { c: number; }
class P implements A { go() { return "p"; } }
class Q implements B { b = 1; go() { return 8; } }
class R extends Q { }
class T implements C { b = 1; c = 2; go() { return 9; } }
class U { b: number = 3; go() { return 10; } }
function went(o: A | B) { return o.go() + "/"; }

function add(x: string) { log += x; }

function main() {
    check("text", shown({ run: x => "s" + x }), "s4!");
    check("number", shown({ run: () => 7 }), "7!");
    check("nothing", shown({ run: () => { add("n"); }, k: 1 }), "undef");
    dropped({ run: () => { add("d"); }, k: 1 });
    dropped({ run: x => { add("s" + x); return ""; } });
    check("arguments", "" + calls, "5");
    twice({ log: s => { add(s); } });
    twice({ x: 1, log: s => { add(s + s); } });
    check("log", log, "nds4abaabb");
    check("interfaces", went(new P()) + went(new Q()) + went(new R()) + went(new T()) + went(new U()), "p/8/8/9/10/");
    assert(failed == 0);
    print("done.");
}
