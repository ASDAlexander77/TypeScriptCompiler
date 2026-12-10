// String append builder: a built string that leaves the function is shrunk to its text when more than 4096 bytes
// and more than a quarter of its length are spare: a new block of its size, the old one freed (the IR test looks
// for that free under -mm=none, which frees nothing else).

function shrinkOnReturn() {
    let s = "";
    for (let i = 0; i < 100000; i++) s += "x";
    return s;
}

function main() {
    const s = shrinkOnReturn();
    assert(s.length == 100000 && s[0] == "x" && s[99999] == "x", "shrinkOnReturn");
    print("done.");
}
