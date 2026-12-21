// Object.entries of a class whose fields are all strings, and an array literal of [string, string] tuples given to a
// call (#2033): under -mm=own each pair holds copies of the strings it reads, and the pair took the copy's only
// reference - the literal, moved into the call's array, was "an object literal that holds a value it owns"
class C { b = "x"; c = "y"; }
class N { first = "a" + 1; last = "b"; }

function len(a: [string, string][]) {
    let n = 0;
    for (const [k, v] of a) n += k.length + v.length;
    return n;
}

function main() {
    const c = new C();
    assert(JSON.stringify(Object.entries(c)) == "[[\"b\",\"x\"],[\"c\",\"y\"]]", "entries of string fields");
    const n = new N();
    const e = Object.entries(n);
    assert(e.length == 2 && e[0][1] == "a1" && e[1][0] == "last", "kept in a local");
    assert(len([["b", c.b], ["c", c.c]]) == 4, "a literal of read strings given to a call");
    let total = 0;
    for (let i = 0; i < 3; i++) {
        total += len([["k" + i, n.first]]);
        total += Object.entries(c).length;
    }
    assert(total == 18, "in a loop");
    c.b = "changed";
    assert(e[0][1] == "a1" && Object.entries(c)[0][1] == "changed", "copies, not the fields");
    print("done.");
}
