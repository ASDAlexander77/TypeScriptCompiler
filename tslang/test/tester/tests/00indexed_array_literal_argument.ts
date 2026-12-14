// regression test (#1385): an array literal of arrays indexed as a call argument, `first([[k1]][0])`.
//
// The type the call expects of its argument (`K[]`) was passed down to the literal being indexed, so `[[k1]]`
// was made a K[] and its element a K: "cast from type 'K' to array type 'K[]' is not supported". The access's
// expected type is its result's, not its array's or its index's.

class K {
    x: number = 2;
}

function first(ks: K[]): number {
    return ks[0].x;
}

function firstN(ns: number[]): number {
    return ns[0];
}

function main() {
    assert(first([[new K()]][0]) == 2, "class element");
    const k2 = new K();
    k2.x = 5;
    assert(first([[k2], [new K()]][1]) == 2, "second literal");
    assert(firstN([[5]][0]) == 5, "number element");
    assert(firstN([[1, 2], [7, 8]][1]) == 7, "second number literal");
    const n: number[] = [[7, 8]][0];
    assert(n[1] == 8, "declared");
    assert(firstN([[3]]?.[0]) == 3, "conditional access");
    print("done.");
}
