// `+[5]` of an array: its text read as a number, as Number([5]) does - `[]` is 0, `[1, 2]` NaN (#2011). The array's
// address was the number. Under -mm=own a string read as a number keeps nothing of it: `Number(f())` of a function's
// string was "a value takes a second reference".
function text() {
    return "12";
}

function main() {
    const empty: number[] = [];
    const one = [5];
    assert(+empty == 0, "+[] is 0");
    assert(+one == 5, "+[5] is 5");
    assert(isNaN(+[1, 2]), "+[1, 2] is NaN");
    assert(-one == -5, "-[5] is -5");
    const x: number = +one;
    assert(x + 1 == 6, "a number to add to");
    assert(Number(one) == 5 && Number(empty) == 0, "Number of an array");
    assert(Number(text()) == 12, "Number of a function's string");
    assert(Number(String(one)) == 5, "Number of an array's text");
    print("done.");
}
