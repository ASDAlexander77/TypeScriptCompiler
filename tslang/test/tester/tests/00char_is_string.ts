// #1540, #1541: a character of a string is a string in TypeScript: two joined with `+` are a string, and it has a string's
// members
function twice(this: string): string { return `${this}${this}`; }

function main() {
    const s = "ABC" + "";

    const a = s[0] + s[1];
    assert(a == "AB" && a.length == 2, "two characters");

    let line = "x";
    line += s[0] + s[1] + s[2];
    assert(line == "xABC", "three, appended");
    assert(s[0] + 1 == "A1" && s[0] + "z" == "Az", "a number, a string");

    let doubled = "";
    let reversed = "";
    for (const c of s) { doubled += c + c; reversed = c + reversed; }
    assert(doubled == "AABBCC" && reversed == "CBA", "for...of");

    let total = 0;
    for (let i = 0; i < s.length; i++) total += (s[i] + s[s.length - 1 - i]).length;
    assert(total == 6, "in a loop");

    assert(s[0].length == 1, "length");
    let lengths = 0;
    for (const c of s) lengths += c.length;
    assert(lengths == 3, "length in for...of");
    assert(s[1].twice() == "BB", "an extension function");

    print("done.");
}
