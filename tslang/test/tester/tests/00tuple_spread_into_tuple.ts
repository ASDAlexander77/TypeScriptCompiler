// A tuple spread into an array literal given a longer tuple type gives each of its fields: `[...pair, 0]` is a
// `[number, number, number]` (#1981). A spread of an array still makes an array.
type Pair = [number, number];

function main() {
    const start: Pair = [1, 2];
    const t: [number, number, number] = [...start, 0];
    assert(t[0] == 1 && t[1] == 2 && t[2] == 0, "a tuple's fields, then one more");
    const q: [number, number, number][] = [[...start, 9]];
    assert(q[0][2] == 9, "an element of an array of tuples");
    const f: [boolean, number, number] = [true, ...start];
    assert(f[0] && f[2] == 2, "after an element");
    const w: [number, number, number, number] = [...start, ...start];
    assert(w[3] == 2, "two spreads");
    const arr = [5, 6];
    const plain = [...arr, 7];
    assert(plain.length == 3, "an array's spread");
    print("done.");
}
