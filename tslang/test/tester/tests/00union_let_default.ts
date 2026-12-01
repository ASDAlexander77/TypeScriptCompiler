// @strict-null false
// `let v: T;` of a union that owns heap memory, without strict null checks: it starts as its type's default -
// "" for a string member, else the zero of a number or boolean member, else an empty array
function main() {
    let s: number[] | string;
    assert(typeof s === "string", "string member: typeof");
    assert(s === "", "string member: empty");
    if (typeof s === "string") {
        assert(s.length == 0, "string member: length");
    }

    let n: number | number[];
    assert(typeof n === "number", "number member: typeof");
    assert(n === 0, "number member: zero");

    let a: number[] | boolean[];
    assert(typeof a === "array", "array member: typeof");

    s = [1, 2];
    assert(typeof s === "array", "assigned");
    print("done.");
}
