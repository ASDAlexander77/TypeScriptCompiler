// `[1, []]` holds a number and an array; `typeof v == "array"` of a union of arrays is those arrays (#2429)
function kind(v: string[] | number[] | number): string {
    if (typeof v == "array") {
        let text = "";
        for (const e of v) text += typeof e + " ";
        return text + v.length;
    }

    return "number " + v;
}

function kindOf<T>(v: T): string {
    if (typeof v == "array") {
        let text = "";
        for (const e of v) text += typeof e + " ";
        return text;
    }

    return "none";
}

function main() {
    const a = [1, []];
    assert(a.length == 2, "two elements");
    assert(typeof a[0] == "number", "a number");
    assert(typeof a[1] == "array", "an array, after it");
    const b = [[], "x"];
    assert(typeof b[0] == "array", "an array, before it");
    assert(typeof b[1] == "string", "a string");
    let n = 3;
    const c = [n, []];
    assert(typeof c[1] == "array", "beside a value not constant");
    const d = [[1, []], []];
    assert(d.length == 2 && d[0].length == 2 && d[1].length == 0, "nested");
    const [x, y] = [1, []];
    assert(x == 1 && y.length == 0, "taken apart");

    assert(kind([1, 2]) == "number number 2", "numbers");
    assert(kind(["a"]) == "string 1", "strings");
    assert(kind(7) == "number 7", "no array");
    assert(kindOf<string[] | number[]>(["a"]) == "string ", "in a generic function");
    assert(kindOf<string[] | number[]>([1]) == "number ", "...the other");
    print("done.");
}
