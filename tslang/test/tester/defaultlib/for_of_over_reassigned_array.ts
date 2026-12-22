// for...of keeps the array it began with when its body assigns the name another one (#2119)
function main() {
    let b = [1, 2, 3];
    let s = "";
    for (const v of b) { s += v; b = []; }
    assert(s == "123", "the array the loop began with");
    assert(b.length == 0, "the name has the new one");
    let words = ["a", "b"];
    s = "";
    for (const w of words) { s += w; words = ["c", "d", "e"]; }
    assert(s == "ab" && words.length == 3, "an array of strings");
    let n = 0;
    for (const v of [1, 2, 3]) { n += v; }
    assert(n == 6, "a literal");
    print("done.");
}
