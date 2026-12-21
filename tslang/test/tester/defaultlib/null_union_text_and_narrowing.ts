// #2053: after `if (x === null) return;` and `if (x === undefined) return;` x is what is left of the union - the optional
// of a union holding null was not narrowed by the null test; `"" + x` of a union holding null gives "null" (it was "can't
// cast from 'null' to 'string'"); and a function taking `number | string | undefined` is given the `s32 | string |
// undefined` elements of `[1, "a", undefined]` (it was "takes 1 argument(s), 3 expected")
function describe(x: string | number | boolean | null | undefined): string {
    if (x === null) return "null";
    if (x === undefined) return "undef";
    switch (typeof x) {
        case "string": return "s" + x.length;
        case "number": return "n" + x;
        default: return "b" + x;
    }
}

function after(x: string | boolean | null | undefined): string {
    if (x === null) return "null";
    if (x === undefined) return "undef";
    const left: string | boolean = x;
    return "v" + left;
}

function text(x: string | number | null): string { return "" + x; }
function text2(x: string | number | undefined): string { return "<" + x + ">"; }

function main() {
    assert([null, undefined, "abc", 3, true].map(describe).join(" ") == "null undef s3 n3 btrue", "describe");
    assert(after("a") == "va" && after(false) == "vfalse" && after(null) == "null" && after(undefined) == "undef", "after");
    assert([1, "a", null].map(text).join() == "1,a,null", "null text");
    assert([1, "a", undefined].map(text2).join() == "<1>,<a>,<undefined>", "undefined text");
    const n: number | string | null = null;
    assert("x" + n == "xnull", "concat null");
    print("done.");
}
