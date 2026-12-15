// #1491: a string given to a let of a union of literals of mixed kinds is the ordinary error, not the cast's
// internal one ("'ts.Cast' op type ['!ts.string'] can't be stored in ...")
function main() {
    const t: "a" | 0 = "a";
    let u = t;
    u = u + "b";
    print(u);
    print("done.");
}
