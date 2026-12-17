// An inner array of a recursive alias is the array it was given: a write to it is seen through both (#1616).
// Not under -mm=own, where the array is moved
type J = string | number | J[];

function main() {
    const inner: J[] = [1, 2];
    const outer: J[] = ["x", inner];
    inner[0] = 9;
    inner.push("p");
    const back = outer[1];
    assert(typeof back != "string" && typeof back != "number" && back.length == 3 && back[0] == 9 && back[2] == "p");
    if (typeof back != "string" && typeof back != "number") back[1] = [7];
    assert(typeof inner[1] != "number" && "" + inner == "9,7,p");
    const all: J[] = [...outer, [inner, inner]];
    assert(all.length == 3 && "" + all == "x,9,7,p,9,7,p,9,7,p");
    print("done.");
}

main();
