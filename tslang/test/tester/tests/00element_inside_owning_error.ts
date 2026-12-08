// __storeInside takes only elements that own nothing: a string element would need the release of the one
// it replaces, which a write through an element assignment does
function main() {
    const s: string[] = ["a"];
    __storeInside(s, 0, "b");
    print("done.");
}
