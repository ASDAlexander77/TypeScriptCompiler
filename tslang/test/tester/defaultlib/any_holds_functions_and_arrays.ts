// What an `any` holds given its type back: an array read by its keys as text (#2100), a function of other parameters
// (#2101), and unions with an array, a dictionary or a shape in them (#2107)
function main() {
    const o: any = { f: [1, 2] };
    const a: any = o.f;
    let seen = "";
    for (const k of Object.keys(a)) seen += k + a[k] + ";";
    assert(seen == "01;12;", "an array in an any by its keys");
    assert(a["1"] == 2 && a["length"] == 2, "by a key written as text");

    let got = "";
    const hs: Array<(...a: any[]) => void> = [];
    const f = (s: string, n: number) => { got += s + n; };
    hs.push(f as any);
    hs.forEach(h => h("a", 1));
    assert(got == "a1", "a function of two parameters called with any[]");

    const u = JSON.parse('["x", "y"]') as string | string[];
    assert(Array.isArray(u) && u.length == 2, "an array out of a union");
    const r = JSON.parse('{"k":["x"],"m":"y"}') as { k: string | string[]; m: string | string[] };
    assert(r.m == "y" && JSON.stringify(r.k) == '["x"]', "fields of a union with an array");
    const mixed = JSON.parse('[1,["x"]]') as (number | string[])[];
    assert(mixed.length == 2 && JSON.stringify(mixed) == '[1,["x"]]', "an array of a union with an array");
    const nested = JSON.parse("[[1,2],[3]]") as number[][];
    assert(nested[0][1] == 2 && nested[1].length == 1, "an array of arrays");
    const d = JSON.parse('{"k":1}') as string | Record<string, number>;
    assert(typeof d === "object" && d["k"] == 1, "a dictionary out of a union");
    print("done.");
}

main();
