// #2847, #2848, #2849: an object literal chosen by `?:` for a union of object types, and one whose field is a chosen text
type R = { ok: true; v: string } | { ok: false; e: string };
type S3 = { k: "a"; a: number } | { k: "b"; b: string } | { k: "c" };
type P = { b: string };
type U = { b: string } | { c: number };

function result(n: number): R { return n > 0 ? { ok: true, v: "v" + n } : { ok: false, e: "e" + n }; }
function orNull(n: number): R | null { return n > 1 ? null : n > 0 ? { ok: true, v: "v" + n } : { ok: false, e: "e" + n }; }
function orMissing(n: number): R | undefined { return n > 0 ? { ok: true, v: "v" + n } : undefined; }
function three(n: number): S3 { return n === 0 ? { k: "a", a: n + 5 } : n === 1 ? { k: "b", b: "b" + n } : { k: "c" }; }
function text(r: R): string { return r.ok ? "" + r.v : "" + r.e; }
function show(s: S3): string { switch (s.k) { case "a": return "" + s.a; case "b": return "" + s.b; default: return "c"; } }

function twoTexts(n: number): U { return { b: n > 0 ? "p" : "z" }; }
function newOrText(n: number): P { return { b: n > 0 ? "p" + n : "z" }; }
function given(t: string | null, u?: string): { b: string; c: string } { return { b: t ?? "none", c: u || "no" }; }
function maybe(t: string, k: boolean): { b: string | null } { return { b: k ? t : null }; }
function orNumber(t: string, k: boolean): { b: string | number } { return { b: k ? t : 5 }; }
function list(n: number): { b: string[] } { return { b: n > 0 ? ["a" + n] : [] }; }
function element(n: number, l: string[]): P { return { b: n > 0 ? l[0] : "z" }; }

function main() {
    assert(text(result(1)) == "v1" && text(result(0)) == "e0", "returned");
    const none = orNull(2), some = orNull(1);
    assert(none === null && some !== null && some.ok && some.v == "v1", "or null");
    const m = orMissing(1);
    assert(m !== undefined && m.ok && m.v == "v1" && orMissing(0) === undefined, "or missing");
    assert(show(three(0)) == "5" && show(three(1)) == "b1" && show(three(2)) == "c", "three members");

    const all: R[] = [];
    for (const n of [1, 0]) all.push(n > 0 ? { ok: true, v: "v" + n } : { ok: false, e: "e" + n });
    assert(text(all[0]) == "v1" && text(all[1]) == "e0", "pushed");
    let r: R = { ok: false, e: "first" };
    for (const n of [1, 0]) r = n > 0 ? { ok: true, v: "v" + n } : { ok: false, e: "e" + n };
    assert(text(r) == "e0", "assigned");

    const u = twoTexts(1);
    assert("b" in u && u.b == "p", "two texts");
    assert(newOrText(1).b == "p1" && newOrText(0).b == "z", "a new text or another");
    const s = "q" + 1;
    const g = given(s, s), d = given(null);
    assert(g.b == "q1" && g.c == "q1" && d.b == "none" && d.c == "no" && s == "q1", "given or a default");
    assert(maybe(s, true).b == "q1" && maybe(s, false).b === null && s == "q1", "a text or null");
    const w = orNumber(s, true).b, x = orNumber(s, false).b;
    assert(typeof w === "string" && w == "q1" && typeof x === "number" && x == 5, "a text or a number");
    assert(list(1).b[0] == "a1" && list(0).b.length == 0, "a list or an empty one");
    assert(element(1, [s]).b == "q1" && element(0, [s]).b == "z", "an element");
    print("done.");
}
