// String append builder: a built string that leaves the function is shrunk to its text when the buffer's spare
// room is more than half of it and more than 4096 bytes (the IR test looks for the second realloc: the shrink's,
// beside the growth's).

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
