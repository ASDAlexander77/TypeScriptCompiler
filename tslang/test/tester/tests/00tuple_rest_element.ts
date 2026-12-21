// A tuple type ending in a rest element (`[name: string, ...nums: number[]]`, #2018): a rest parameter of it takes the
// elements before it, then any number after them; `[n, ...r] = t` takes that array; `t.length` counts it; `t[i]` from
// it on is its element. They took a fixed count of arguments ("expected 2 arguments for the rest parameter").
type Args = [name: string, ...nums: number[]];
type Words = [count: number, ...words: string[]];

function f(...a: Args) { const [n, ...r] = a; let s = 0; for (const x of r) s += x; return n + s; }
function g(...a: [string, ...number[]]) { const [n, ...r] = a; return n + r.length + ":" + a.length; }
function h(a: Args) { return a.length; }
function k(): Args { return ["k", 4, 5]; }
function at(a: Args) { return a[0] + a[1] + ":" + a[2]; }
function join(...w: Words) { const [c, ...ws] = w; let s = "" + c; for (const x of ws) s += "," + x; return s; }
function last<T>(t: [T, ...T[]]): T { const [a, ...r] = t; return r.length > 0 ? r[r.length - 1] : a; }

class C { constructor(public n: number) {} }
function cs(...a: [string, ...C[]]) { const [s, ...r] = a; let n = 0; for (const c of r) n += c.n; return s + n; }

function main() {
    assert(f("s", 1, 2, 3) == "s6", "three after the name");
    assert(f("t") == "t0", "none after it");
    assert(g("u", 7, 8) == "u2:3", "unlabelled");
    assert(g("v") == "v0:1", "unlabelled, none");
    const t: Args = ["w", 1, 2];
    assert(h(t) == 3 && h(["x"]) == 1, "length");
    const [kn, ...kr] = k();
    assert(kn == "k" && kr.length == 2 && kr[1] == 5, "returned");
    assert(f(...t) == "w3", "spread in");
    assert(at(["x", 2, 5]) == "x2:5", "element reads");
    for (let i = 0; i < 3; i++) {
        const w = "w" + i;
        assert(join(i, w, w + "!") == i + "," + w + "," + w + "!", "strings made in a loop");
    }

    assert(join(9) == "9", "no strings");
    assert(last([1, 2, 3]) == 3 && last(["a"]) == "a", "generic");
    assert(cs("c", new C(1), new C(2)) == "c3" && cs("d") == "d0", "objects");
    const ws: Words = [2, "x" + 1, "y" + 2];
    assert(join(...ws) == "2,x1,y2", "spread of made strings");
    print("done.");
}
