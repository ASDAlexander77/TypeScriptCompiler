// A tuple made in a branch of `?:` of a parameter or a local that goes on living (#1661: -mm=own freed it twice)
function last(s: string, c: boolean) {
    const p: [string, string] = c ? [s + "!", "k" + s] : [s + "?", s];
    return p[1].length + p[0].length;
}

function usedAfter(s: string, c: boolean) {
    const p: [string, string] = c ? [s, s + "?"] : [s + "!", s];
    return p[0] + "/" + p[1] + "/" + s;
}

function main() {
    let n = 0;
    const k = { name: "n" + 1 };
    for (let i = 0; i < 100; i++) {
        const even = i % 2 == 0;
        const s = "text " + (i % 10);
        n += last(s, even);
        assert(usedAfter(s, even) == (even ? s + "/" + s + "?/" + s : s + "!/" + s + "/" + s));
        const r: [string, string] = even ? [k.name, s] : [s, k.name];
        n += r[0].length + s.length;
    }

    assert(n == 2350);
    assert(k.name == "n1");
    print("done.");
}

main();
