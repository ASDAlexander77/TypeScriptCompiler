// An array of callbacks taken out of a Map with `?? []` and put back (#2102)
function main() {
    let got = "";
    const hs = new Map<string, Array<(s: string) => void>>();
    const l = hs.get("k") ?? [];
    l.push(s => { got += s; });
    hs.set("k", l);
    assert(hs.get("k")!.length == 1, "put back");
    hs.get("k")!.forEach(h => h("a"));
    assert(got == "a", "called");
    print("done.");
}

main();
