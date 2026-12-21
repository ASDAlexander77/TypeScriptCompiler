// String(s) of a string is a new string under -mm=own, as `"" + s` is: a replace callback `(m, i) => String(i)`
// returned its parameter, a borrow, and was refused (#2024)
function up(s: string) { return String(s); }

function main() {
    assert("aaa".replace(/a/g, (m, i) => String(i)) == "012", "the match index");
    assert("abc".replace(/b/, (m) => String(m)) == "abc", "the match");
    const t = "x";
    const u = String(t);
    assert(u == "x" && up("y") == "y" && String("lit") == "lit", "String of a string");
    print("done.");
}
