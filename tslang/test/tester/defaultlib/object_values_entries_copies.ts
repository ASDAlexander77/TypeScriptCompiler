// -mm=own takes what Object.values, Object.entries and Object.fromEntries give as copies, as gc and rc share it:
// Object.values of a Record<string, string[]> (#2026), Object.fromEntries of pairs (#1967), Object.entries of a class
// with a string field and a tuple literal of a string field (#2027). They were borrows refused inside the library.
class C { a = 1; b = "x"; }

function main() {
    const ws = ["eat", "tea", "tan", "ate", "nat", "bat"];
    const g: Record<string, string[]> = {};
    for (const w of ws) { const k = [...w].sort().join(""); (g[k] ??= []).push(w); }
    assert(Object.values(g).map(a => a.join("/")).join(" ") == "eat/tea/ate tan/nat bat", "values of string arrays");
    let n = 0;
    for (const [k, v] of Object.entries(g)) n += k.length + v.length;
    assert(n == 15, "entries of string arrays");

    const nums: Record<string, number[]> = { a: [1, 2] };
    assert(Object.values(nums)[0].length == 2, "values of number arrays");

    const o = Object.fromEntries([["x", 1], ["y", 2]]);
    assert(JSON.stringify(o) == "{\"x\":1,\"y\":2}", "fromEntries");

    const c = new C();
    assert(JSON.stringify(Object.entries(c)) == "[[\"a\",1],[\"b\",\"x\"]]", "entries of a class");
    const p: [string, number | string] = ["b", c.b];
    assert(p[1] == "x", "a tuple literal of a string field");
    print("done.");
}
