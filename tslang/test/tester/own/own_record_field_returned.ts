// A field of a record literal the function made, returned as the record ends: it moves out of the record,
// whose release frees the rest (it was refused, "a value that borrows a field cannot be stored").
class N {
    constructor(public x: number) {}
}

function mk(i: number) {
    return new N(i);
}

function first() {
    const r = { a: mk(1), b: mk(2) };
    return r.a;
}

function main() {
    print("first", first().x);
}

