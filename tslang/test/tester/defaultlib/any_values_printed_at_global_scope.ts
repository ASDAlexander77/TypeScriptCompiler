// A for...of element of a global iterator over `any` values, printed: under -mm=own the text of an `any` is made by a
// helper that read an Error by calling its toString, which took its parameter for an owner, and the element - a borrow
// of the iterator - was "used after 'it' is released" (the library's map_values/map_iterator, #2039).
const m = new Map();
m.set("0", "foo");
m.set(1, "bar");
const it = m.values();
let all = "";
for (const v of it) {
    print(v);
    all += String(v) + ",";
}

assert(all == "foo,bar,", "values");

function main() {
    try {
        throw new Error("boom");
    } catch (e: any) {
        assert(String(e) == "Error: boom", "an Error's text");
    }

    const e: any = new Error();
    assert(String(e) == "Error", "an Error with no message");
    print("done.");
}
