// A named function given to map over an array literal mixing null, strings, numbers and arrays: the literal's numbers are
// s32 and its arrays s32[], and a function that takes `number` and `number[]` for them takes each element, converted
// (#1971: "it takes 1 argument(s), 3 expected"). Not -mm=own, where the union's conversion is refused.
function describe(x: string | number | null | number[]) {
    return x == null ? "n" : typeof x == "number" ? "#" + x : Array.isArray(x) ? "a" + x.length : "s";
}

// (joined here: the test runs without the default library, which has `join`)
function joined<I>(xs: I, sep = ",") {
    let r = "";
    let first = true;
    for (const x of xs) {
        r += (first ? "" : sep) + x;
        first = false;
    }
    return r;
}

function main() {
    assert(joined([null, "hi", 3, [1, 2]].map(describe), " ") == "n s #3 a2", "every kind");
    assert(joined([1, [2]].map(describe), " ") == "#1 a1", "numbers and arrays of them");
    print("done.");
}
