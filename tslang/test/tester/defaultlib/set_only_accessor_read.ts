// A set accessor with no get accessor is read as `undefined`, as in JavaScript (#2031): Object.values, JSON.stringify
// and for...in read every key, and the read was "property does not have get accessor".
function main() {
    let m = 5;
    const p = { a: 1, set c(v: number) { m = v; } };
    p.c = 7;
    assert(m == 7, "the set accessor still sets");
    assert(Object.keys(p).join(",") == "a,c", "its key");
    assert(Object.values(p).length == 2, "its value is one of the values");
    assert(p.c === undefined, "read as undefined");
    assert(JSON.stringify(p) == "{\"a\":1}", "JSON leaves it out");
    print("done.");
}
