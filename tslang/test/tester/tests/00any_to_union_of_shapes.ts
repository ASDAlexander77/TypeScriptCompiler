// `any` to a union of several object shapes and something else (`{ a: number } | { b: string } | null`), and an array of
// such elements as `any`: "'ts.Cast' op type ['!ts.any'] can't be stored in", which failed the whole module
// (JSON.stringify([1, { a: 1 }, { b: "x" }, null]))
function key(i: number) {
    return i;
}

type Entry = null | string | { a: string } | { b: boolean };

function box(i: number): any {
    const a: { a: string } = { a: "x" };
    const b: { b: boolean } = { b: true };
    return i == 0 ? a : i == 1 ? b : i == 2 ? "s" : null;
}

function kind(i: number): string {
    const e = <Entry>box(i);
    if (e === null) return "null";
    if (typeof e === "string") return "text " + e;
    if ("a" in e) return "a " + e.a;
    return "b " + e.b;
}

function main() {
    assert(kind(0) == "a x", "the first shape");
    assert(kind(1) == "b true", "the second shape");
    assert(kind(2) == "text s", "a string");
    assert(kind(3) == "null", "null");

    const list = [1, { a: 1 }, { b: "x", c: [1, 2] }, null, "s"];
    const all: any = list;
    assert(all.length == 5 && all[key(0)] == 1 && all[key(3)] === null && all[key(4)] == "s", "read");
    assert(all[key(1)]["a"] == 1 && all[key(2)]["b"] == "x", "fields");
    all[key(0)] = "t";
    all[key(4)] = null;
    all[key(3)] = 7;
    assert(list[0] == "t" && list[4] === null && list[3] == 7, "written");
    all[key(0)] = all[key(2)];
    assert(all[key(0)]["b"] == "x", "a shape written");

    let threw = false;
    try {
        all[key(0)] = { z: true };
    } catch (e) {
        threw = true;
    }

    assert(threw, "another shape");
    print("done.");
}
