// A field an untyped literal makes `null` or `undefined` may be anything once the variable is given as an `any`

function fill(o: any) {
    o.x = 5;
    o.y = "s";
}

function main() {
    const o = { x: null, y: undefined, z: 1 };
    fill(o);
    assert(o.x == 5 && o.y == "s" && o.z == 1, "given to a parameter");

    const q = { v: null };
    const held: any[] = [];
    held.push(q);
    held[0].v = "t";
    assert(q.v == "t", "put in an array");
}

main();
print("done.");
