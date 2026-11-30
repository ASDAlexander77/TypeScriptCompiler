// Array.from with a map function and of an array-like object, against the real default library (whose from takes
// one argument). `Array.from(x, f)` is `Array.from(x).map(f)`: the arrow takes map's types (it was "can't find type
// by name: TGenParam_x"). `Array.from({ length: n })` is n elements, each undefined (it gave `[ 3 ]`).
function main() {
    const tens = Array.from([1, 2, 3], (x) => x * 10);
    assert(tens.length == 3 && tens[0] == 10 && tens[2] == 30, "an array, mapped");

    const sums = Array.from([5, 6], (x, i) => x + i);
    assert(sums[0] == 5 && sums[1] == 7, "the index is given too");

    const evens = Array.from({ length: 4 }, (_, i) => i * 2);
    assert(evens.length == 4 && evens[3] == 6, "{ length: n } and the index");

    const empties = Array.from({ length: 3 });
    assert(empties.length == 3, "{ length: n } alone is n elements");

    const n = 2;
    const fromVariable = Array.from({ length: n }, (_, i) => "x" + i);
    assert(fromVariable.length == 2 && fromVariable[1] == "x1", "a length known at run time");

    const letters = Array.from("ab", (c) => c + "!");
    assert(letters.length == 2 && letters[1] == "b!", "a string, mapped");

    const unique = Array.from(new Set([1, 2, 2, 3]), (v) => v * v);
    assert(unique.length == 3 && unique[2] == 9, "a Set, mapped");

    print("done.");
}
