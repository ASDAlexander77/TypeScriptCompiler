// An object given to a union of object types is one of them. One with the fields of several, of which none has them all, is an
// error (union-of-two/, #2925); what is one of them, or has fields no member has, is given as ever
type Either = { x: number } | { y: number };
type All = { x: number } | { y: number } | { x: number; y: number };
type More = { id: number } | { id: number; name: string };
type Tagged = { kind: "a"; x: number } | { kind: "b"; y: number };
type Optional = { x: number; label?: string } | { y: number };

function either(v: Either): string { return "x" in v ? "x" + v.x : "y" + v.y; }
function all(v: All): string { return `${"x" in v} ${"y" in v}`; }
function more(v: More): string { return "name" in v ? v.name + v.id : "no name " + v.id; }
function tagged(v: Tagged): number { return v.kind == "a" ? v.x : v.y; }
function optional(v: Optional): string { return "y" in v ? "y" + v.y : "x" + v.x + (v.label ?? "-"); }

function main() {
    print(either({ x: 1 }), either({ y: 2 }));
    const wide = { x: 3, z: 4 };
    print(either(wide));
    const wideY = { y: 5, z: "t" };
    print(either(wideY));

    // a member with all of the fields takes it
    print(all({ x: 1, y: 2 }), all({ x: 1 }), all({ y: 2 }));
    const both = { x: 6, y: 7 };
    print(all(both));
    const list: All[] = [{ x: 1 }, { y: 2 }, { x: 3, y: 4 }];
    for (const v of list) print(all(v));

    print(more({ id: 1 }), more({ id: 2, name: "n" }));
    const named = { id: 3, name: "m", other: true };
    print(more(named));
    print(tagged({ kind: "a", x: 8 }), tagged({ kind: "b", y: 9 }));
    print(optional({ x: 1, label: "l" }), optional({ x: 2 }), optional({ y: 3 }));
    const labelled = { x: 4, label: "k" };
    print(optional(labelled));
    print("done.");
}

main();
