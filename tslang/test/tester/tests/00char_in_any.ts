// #1558: a character of a string held in an `any` is a string there
function same(a: any, b: any) { return a === b; }

function text(x: unknown) { return typeof x === "string" ? "string" : "other"; }

function main() {
    const s = "abc" + "";
    const o: any = s[0];
    assert(o == "a" && o === "a" && !(o == "b"), "compared");
    assert(typeof o === "string", "typeof");
    assert(same(s[1], "b") && !same(s[1], "c"), "an argument");
    assert(text(s[2]) == "string", "an unknown");
    print("done.");
}
