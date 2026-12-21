// An object literal whose accessors capture a local keeps the captures in a hidden field, `.captured`. No program sees
// it: JSON.stringify read it as a key and failed to compile (#2008), Object.keys and for...in listed it (#2009). A
// spread reads the getter, as JavaScript does - the copy's field is what it gave then - where it crashed (#2010).
function main() {
    let n = 0;
    const o = { get v() { return n; } };
    // (not yet under -mm=own: #2029)
    if (__MEMORY_MODEL__ != "own") {
        assert(JSON.stringify(o) == "{\"v\":0}", "JSON of a capturing getter");
    }

    let m = 5;
    const p = { a: 1, get b() { return m; }, set c(v: number) { m = v; } };
    assert(Object.keys(p).join(",") == "a,b,c", "Object.keys has no hidden field");
    let walked = "";
    for (const k in p) walked += k;
    assert(walked == "abc", "for...in has no hidden field");
    const p2 = { a: 1, get b() { return m; } };
    assert(Object.values(p2).join(",") == "1,5" && Object.entries(p2).length == 2, "values and entries");

    let q = 0;
    const src = { a: 1, get b() { return ++q; } };
    const c1 = { ...src };
    assert(c1.b == 1 && c1.b == 1 && c1.a == 1 && q == 1, "a spread reads the getter once");
    const c2 = { x: 9, ...src, y: 8 };
    assert(c2.b == 2 && c2.x == 9 && c2.y == 8 && q == 2, "a spread after a field");
    assert(Object.keys(c2).join(",") == "x,a,b,y", "the copy's keys");
    const plain = { get k() { return 7; } };
    const c3 = { ...plain };
    assert(c3.k == 7, "a getter that captures nothing");
    print("done.");
}
