// An object literal's keys are in the order its members are written, an accessor or a method among the fields (#2035):
// `{ get size() {...}, k: 1 }` gave {"k":1,"size":2} - the fields first, then the methods and accessors.
function main() {
    const p = { get size() { return 2; }, k: 1, m() { return 3; }, set size(v: number) {}, z: 2 };
    assert(JSON.stringify(p) == '{"size":2,"k":1,"z":2}', "stringify");
    let keys = "";
    for (const key in p) keys += key + ",";
    assert(keys == "size,k,m,z,", "for...in");
    assert(p.size == 2 && p.k == 1 && p.m() == 3 && p.z == 2, "members read");

    let n = 10;
    const counter = { inc() { n++; return this.count + n; }, count: 5, get double() { return this.count * 2; } };
    assert(counter.inc() == 16 && counter.double == 10, "methods and a capture");
    let ckeys = "";
    for (const key in counter) ckeys += key + ",";
    assert(ckeys == "inc,count,double,", "keys with a capture");
    assert(Object.keys(p).join(",") == "size,k,m,z", "Object.keys");

    // quoted and numeric names: as written
    const q = { 2: "two", "b-c": 1, get size() { return 7; } };
    let qkeys = "";
    for (const key in q) qkeys += key + ",";
    assert(qkeys == "2,b-c,size,", "quoted and numeric keys");
    assert(q.size == 7 && q["b-c"] == 1, "quoted members read");

    // a plain-data literal keeps its order
    assert(JSON.stringify({ z: 1, a: 2, m: 3 }) == '{"z":1,"a":2,"m":3}', "plain data");
    print("done.");
}
