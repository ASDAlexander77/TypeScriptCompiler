// A named function given to map over an array literal mixing null, strings, numbers and arrays: the literal's numbers are
// s32 and its arrays s32[], and a function that takes `number` and `number[]` for them takes each element, converted
// (#1971: "it takes 1 argument(s), 3 expected"). Not -mm=own, where the union's conversion is refused.
function describe(x: string | number | null | number[]) {
    return x == null ? "n" : typeof x == "number" ? "#" + x : Array.isArray(x) ? "a" + x.length : "s";
}

function main() {
    assert([null, "hi", 3, [1, 2]].map(describe).join(" ") == "n s #3 a2", "every kind");
    assert([1, [2]].map(describe).join(" ") == "#1 a1", "numbers and arrays of them");
    print("done.");
}
