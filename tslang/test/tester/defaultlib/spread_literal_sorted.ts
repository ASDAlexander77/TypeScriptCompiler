// sort/reverse/fill of an array literal with a spread in it gives that literal (#2041): `[...new Set(xs)].sort(f)`.
// Under -mm=own the literal was read out of the slot it was filled in, and the result was "'u' takes a second
// reference" (#2034 covered a literal without a spread).
function main() {
    const u = [...new Set([3, 1, 3, 2])].sort((a, b) => a - b);
    assert(u.join(",") == "1,2,3", "a set's values sorted");

    const xs = [3, 1, 2];
    const sorted = [...xs].sort((a, b) => a - b);
    assert(sorted.join(",") == "1,2,3" && xs.join(",") == "3,1,2", "a copy sorted, the original kept");
    assert([0, ...xs].reverse().join(",") == "2,1,3,0", "reverse");
    assert([...xs, 4].fill(7).join(",") == "7,7,7,7", "fill");

    const words = ["b" + 1, "a" + 2];
    const ws = [...words].sort();
    assert(ws.join(",") == "a2,b1" && words.join(",") == "b1,a2", "strings");
    print("done.");
}
