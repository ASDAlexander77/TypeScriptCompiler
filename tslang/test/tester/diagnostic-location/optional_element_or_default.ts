// `t[1] || "none"` of an optional element takes the element where it is true, so where it is there: no warning
// "casting from optional (undefined) value", which it gave with no place (#1998)
type T = [number, string?];

function main() {
    const a: T = [1];
    const b: T = [2, "x"];
    assert((a[1] || "none") == "none", "missing element");
    assert((b[1] || "none") == "x", "present element");

    const staff: [number, string, string?][] = [[0, "Adankwo"], [1, "Aneurin", "Supervisor"]];
    let roles = "";
    for (const v of staff) roles += (v[2] || "-") + ";";
    assert(roles == "-;Supervisor;", "in a loop");

    print("done.");
}
