// #1547: a variable, a field or an element that began as a character of a string is a string: one put there later was cut to
// a byte of it
class Holder { c = "abc"[0]; }

let first = "xyz"[0];

function firstOf(s: string) { return s[0]; }

// as the default library's charCodeAt reads it
function codeOf(s: string): int { return firstOf(s); }

function over<V>(xs: string[], f: (x: string) => V): V[] {
    const r: V[] = [];
    for (const x of xs) r.push(f(x));
    return r;
}

function main() {
    const s = "abc" + "";

    let t = s[0];
    t += "z";
    assert(t == "az", "+=");
    t = "long";
    assert(t == "long" && t.length == 4, "a variable");
    t = s[2];
    assert(t == "c", "a character again");

    let inner = s[1];
    const change = () => { inner = "changed"; };
    change();
    assert(inner == "changed", "from a closure");

    let best = s[0];
    for (const c of s) if (c > best) best = c;
    assert(best == "c", "the last one");

    let only = s[1];
    assert(only == "b" && only.length == 1, "never assigned");

    first = "global";
    assert(first == "global", "a module variable");

    const o = { c: s[0], n: 1 };
    o.c = "field";
    assert(o.c == "field" && o.n == 1, "an object's field");

    const h = new Holder();
    assert(h.c == "a", "a class field's start");
    h.c = "member";
    assert(h.c == "member", "a class field");

    const a = [s[0], s[1]];
    a.push("pushed");
    assert(a.length == 3 && a[0] == "a" && a[1] == "b" && a[2] == "pushed", "an array");

    const all = [...s];
    all.push("more");
    assert(all.length == 4 && all[0] == "a" && all[2] == "c" && all[3] == "more", "a string spread");

    const written = [..."ab"];
    written.push("more");
    assert(written.length == 3 && written[1] == "b" && written[2] == "more", "a string written there");

    let [x, y] = s;
    x = "destructured";
    assert(x == "destructured" && y == "b", "a pattern");

    const bytes: char[] = [...s];
    assert(bytes.length == 3 && bytes[1] == s[1], "characters where they are asked for");

    let r = firstOf(s);
    r = "returned";
    assert(r == "returned", "a function's result");
    assert(codeOf("A") == 65, "a function's result as a code");

    const firsts = over(["ab", "cd"], x => x[0]);
    firsts.push("long");
    assert(firsts[0] == "a" && firsts[1] == "c" && firsts[2] == "long", "a callback's results");

    print("done.");
}
