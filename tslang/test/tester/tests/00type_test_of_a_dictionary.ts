// `v is V` of a dictionary asks whether the object's fields are values of it: an object with a field of several types said yes,
// and was then refused as an entry (#3050). A conditional type asks all of a field's union too
type Item = { c: string; r: "a" | "b" };
type Fits<T, U> = T extends U ? "yes" : "no";

function fits<V extends T, T>(t: V): t is V {
    return true;
}

function ask<T, V>(a: T, v: V) {
    if (fits<T, V>(a)) {
        const made = <V>a;
        return made ? "fits" : "made none";
    }

    return "no";
}

function main() {
    const item: Item = { c: "x", r: "a" };
    const none: Fits<Item, { r: number[] }> = "no";
    const all: Fits<Item, { r: string }> = "yes";
    const some: Fits<{ r: string | number }, { r: number }> = "no";
    assert(none == "no" && all == "yes" && some == "no", "conditional types");
    assert(ask(item, item) == "fits" && ask(item, 1) == "no", "type tests");
    print("done.");
}

main();
