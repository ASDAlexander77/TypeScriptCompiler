// `a[i] = v` under every model, the paths -mm=own's growth takes since a write inside the array skips the
// growth (GitHub #1144 item 6): inside, at the end, far past it, on an empty array, and of elements the
// array owns.
function inside(a: number[]) {
    for (let i = 0; i < a.length; i++) a[i] = i * 2;
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    inside(a);
    assert(a.length == 4 && a[3] == 6, "inside: no growth, values written");

    a[4] = 8;
    assert(a.length == 5 && a[4] == 8, "at the end: grows by one");

    a[9] = 18;
    assert(a.length == 10 && a[7] == 0 && a[9] == 18, "far past the end: grows, the gap is 0");

    let e: number[] = [];
    e[0] = 1;
    assert(e.length == 1 && e[0] == 1, "an empty array: grows");

    // (no negative index here: `n[-1] = v` grows nothing, but its element store below the block is still made, in
    // every model - a write over the block's header word, not something to run)
    const n: number[] = [1, 2];

    const s: string[] = ["a"];
    s[0] = "b" + n.length;
    s[2] = "c" + n.length;
    assert(s.length == 3 && s[0] == "b2" && s[2] == "c2", "elements the array owns");

    print("done.");
}
