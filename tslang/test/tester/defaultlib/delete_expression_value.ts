// `delete o.x` is an expression: true, as JavaScript's is for a property it deletes or that is not there (#2013). It had
// no value: `print(delete o.x)` lost the argument and `const r = delete o.x` made no `r`.
function main() {
    const o: { [k: string]: number } = { x: 1, y: 2 };
    const r = delete o.x;
    assert(r, "delete gives true");
    assert(!("x" in o), "x is gone");
    assert(delete o.missing, "true for a key that is not there");
    const both = [delete o.y, "y" in o];
    assert(both[0] === true && both[1] === false, "as an element");
    assert(Object.keys(o).length == 0, "nothing left");
    delete o.z;
    print("done.");
}
