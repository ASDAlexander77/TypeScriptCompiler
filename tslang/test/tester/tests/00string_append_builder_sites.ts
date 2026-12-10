// String append builder: forms that are append sites too (the IR test wants two ts.StringAppend, one per site
// below, and no capacity reset right before the RetainSlot that follows a variable's initializer):
//   s += s             the part is the buffer itself, read where it is after it grew
//   s += c ? a : b     the read and the `+` in different blocks, the variable untouched on every path between

function selfSite() {
    let s = "ab";
    for (let i = 0; i < 12; i++) s += s;
    assert(s.length == 8192, "selfSite length");
    for (let i = 0; i < 8192; i += 2) assert(s[i] == "a" && s[i + 1] == "b", "selfSite text");
}

function conditionalSite() {
    let s = "";
    for (let i = 0; i < 1000; i++) s += i % 2 == 0 ? "a" : "bb";
    assert(s.length == 1500, "conditionalSite length");
    assert(s[0] == "a" && s[1] == "b" && s[2] == "b" && s[3] == "a", "conditionalSite text");
}

// the variable written on a path between the read and the `+`: not a site, the text as JavaScript gives it
function conditionalWrite() {
    let t = "x";
    for (let i = 0; i < 2; i++) t += i == 0 ? (t = "q") : "r";
    assert(t == "xqr", "conditionalWrite");
}

function main() {
    selfSite();
    conditionalSite();
    conditionalWrite();
    print("done.");
}
