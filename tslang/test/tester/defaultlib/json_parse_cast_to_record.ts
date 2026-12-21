// A JSON.parse object cast to a Record of another value type: it was unboxed as that dictionary class and threw
// "Can't cast from any type" - it is a new dictionary of its entries, each cast to the value type (#2060). Under -mm=own
// a Record boxed as itself is copied too, and a string entry made a new string (#2064).
function main() {
    const o: any = JSON.parse('{"a":1,"b":2.5}');
    const r = <Record<string, number>>o;
    assert(r["a"] == 1 && r["b"] == 2.5, "entries");
    assert(JSON.stringify(r) == '{"a":1,"b":2.5}', "stringify");
    let sum: number = 0;
    for (const k in r) sum += r[k];
    assert(sum == 3.5, "for...in");

    const names = <Record<string, string>>JSON.parse('{"x":"one","y":"two"}');
    assert(names["y"] == "two" && Object.keys(names).join(",") == "x,y", "strings");

    const same: any = r;
    assert((<Record<string, number>>same)["a"] == 1, "a Record boxed is itself");
    print("done.");
}
