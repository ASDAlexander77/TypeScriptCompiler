// --sanitize=address under rc and own: what LeakSanitizer found given back by nothing, each given back now
// (sanitize-address.cmake runs it clean: no report)

// a bigint made a string: a buffer of its own (castToStringAllocates); `print(5n)`, `"" + b` leaked it
function bigintText(b: bigint) {
    const s = "" + b;
    print(s, b);
}

// the receiver of an array builtin made from a constant array: a copy on the heap that nothing held
function reduced() {
    return [1, 2, 3].reduce((s, v) => s + v, 0);
}

// a tag's strings, an array made from the constant strings (-mm=own)
function tag(strs: TemplateStringsArray, ...x: any[]): string {
    return strs[0];
}

// an array literal given to a union parameter (-mm=own), and one such parameter keeps
function lengthOf(u: number[] | string) {
    return typeof u == "string" ? 0 : u.length;
}

let kept: number[] | string = "";
function keep(u: number[] | string) {
    kept = u;
}

function main() {
    bigintText(5n);
    assert(reduced() == 6, "reduce");
    assert(tag`Hello ${123} World` == "Hello ", "tag");
    assert(lengthOf([7, 8]) == 2, "union parameter");
    keep([1, 2, 3]);
    assert(lengthOf(kept) == 3, "kept through a union parameter");
    print("done.");
}
