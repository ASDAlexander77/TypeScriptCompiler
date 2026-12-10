// String append builder: a million appends of one character in time on every model (before it, each append
// copied the whole string: minutes).

function main() {
    let s = "";
    for (let i = 0; i < 1000000; i++) s += "[";
    assert(s.length == 1000000, "million");
    print("done.");
}
