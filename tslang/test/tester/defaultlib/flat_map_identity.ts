// #2089: `flatMap(x => x)` of an array of arrays, whose elements -mm=own has to copy

class P {
    constructor(public n: number) {}
}

function main() {
    const nested = [["a", "b"], ["c"]];
    const flat = nested.flatMap(x => x);
    assert(flat.length == 3 && flat[0] == "a" && flat[2] == "c", "strings");
    assert(nested.length == 2 && nested[0].length == 2 && nested[0][1] == "b", "the source is as it was");

    const numbers = [[1, 2], [3]].flatMap((x) => (x));
    assert(numbers.length == 3 && numbers[2] == 3, "numbers");

    const mapped = nested.map(x => [...x]);
    assert(mapped.length == 2 && mapped[0][0] == "a" && nested[0][0] == "a", "map of copies");
    print("done.");
}
