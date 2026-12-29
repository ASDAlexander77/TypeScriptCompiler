// A long text added to through a call, a callback's result or a captured variable is grown in place when nothing else
// holds it (#2665): every reader still sees its own text. Long ones, so the block is one that grows.

// is the text the piece, over and over? Read character by character: no append in it
function is(s: string, piece: string, count: number, what: string) {
    let same = s.length == piece.length * count;
    for (let i = 0; same && i < s.length; i++) same = s[i] == piece[i % piece.length];
    if (!same) print(what, s.length, s);
    assert(same, what);
}

function startsWith(s: string, start: string): boolean {
    let same = s.length >= start.length;
    for (let i = 0; same && i < start.length; i++) same = s[i] == start[i];
    return same;
}

function add(s: string, x: string): string { return s + x; }

function each(parts: string[], f: (x: string) => void) { for (const x of parts) f(x); }

function fold(parts: string[], f: (s: string, x: string) => string, start: string): string { let s = start; for (const x of parts) s = f(s, x); return s; }

function main() {
    const parts: string[] = [];
    for (let i = 0; i < 400; i++) parts.push("p" + 1 + "q");

    is(fold(parts, (s, x) => s + x, ""), "p1q", 400, "a callback's result");
    is(fold(parts, (s, x) => { const t = s + x; return t; }, ""), "p1q", 400, "through a const");
    is(fold(parts, (s, x) => x + s, ""), "p1q", 400, "in front");
    is(fold(parts, (s, x) => x + s + x, ""), "p1q", 800, "both ends");

    // the text joined to itself: what is copied is the block that grows
    let self = "seed";
    for (let i = 0; i < 9; i++) self = add(self, self);
    is(self, "seed", 512, "itself");

    // the text before is held by something else
    let kept = fold(parts, (s, x) => s + x, "");
    const before = kept;
    for (let i = 0; i < 50; i++) kept = add(kept, "z");
    is(before, "p1q", 400, "the text before");
    assert(kept.length == 1250 && startsWith(kept, before) && kept[1200] == "z" && kept[1249] == "z", "the text after");

    const o = { t: before + "!" };
    const p = { t: o.t };
    for (let i = 0; i < 30; i++) o.t = add(o.t, "ab");
    assert(p.t.length == 1201 && o.t.length == 1261 && startsWith(o.t, p.t) && o.t[1260] == "b", "a field");

    // captured by the callback
    let u = "";
    each(parts, x => { u += x; });
    is(u, "p1q", 400, "captured");

    let one = "", two = "";
    each(parts, x => { one += x; two = two + one.length % 10; });
    assert(two.length == 400 && startsWith(two, "36925"), "two captured");
    is(one, "p1q", 400, "two captured, the first");

    // read by another function between two appends, and held there
    let c = "";
    let seen = 0;
    const look = () => { seen += c.length; };
    each(parts, x => { c += x; look(); c += "."; });
    is(c, "p1q.", 400, "looked at");
    assert(seen == 3 * 400 + 4 * (399 * 400 / 2), "seen");

    let m = "s";
    let lengths = 0;
    each(parts, x => { for (let j = 0; j < 3; j++) { m += x; const held = m; m += "!"; lengths += held.length; } });
    assert(m.length == 1 + 4 * 1200, "held between");
    assert(lengths == 1200 * 4 + 4 * (1199 * 1200 / 2), "the held lengths");

    // left by an exception
    let count = 0;
    let caught = 0;
    try {
        fold(parts, (s, x) => { if (++count == 300) throw s.length; return s + x; }, "");
    } catch (e: number) {
        caught = e;
    }

    assert(caught == 299 * 3, "thrown");

    print("done.");
}
