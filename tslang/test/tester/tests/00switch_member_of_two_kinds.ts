// A switch covers every value when a member of the union has two kinds (#2748)
let got = "";
function put(text: string) { got += text + ";"; }

type E = { k: "num"; v: number } | { k: "add" | "mul"; l: number };
interface A { kind: "a" | "b"; n: number }
interface B { kind: "c"; s: string }
type U = A | B;

function ev(e: E): number { switch (e.k) { case "num": return e.v; case "add": return e.l; case "mul": return -e.l; } }
function text(u: U): string { switch (u.kind) { case "a": return "a" + u.n; case "b": return "b" + u.n; case "c": return u.s; } }
function rest(u: U): string {
    switch (u.kind) {
        case "a": case "b": return "ab";
        case "c": return "c";
        default: const none: never = u; return none;
    }
}

function main() {
    put(`${ev({ k: "mul", l: 2 })} ${ev({ k: "add", l: 2 })} ${ev({ k: "num", v: 3 })}`);
    put(`${text({ kind: "b", n: 1 })} ${text({ kind: "c", s: "S" })} ${rest({ kind: "a", n: 1 })}`);
    assert(got == "-2 2 3;b1 S ab;", got);
    print("done.");
}

main();
