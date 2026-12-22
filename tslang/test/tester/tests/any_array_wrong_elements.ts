// #2199: an array in an `any` cast to an array of another element type is a TypeError; its elements were read as the type's
function main() {
    let caught = 0;
    const numbers: any = [1, 2];
    try {
        const texts = <string[]>numbers;
        print(texts.length);
    } catch (e: any) {
        caught++;
    }

    const texts: any = ["a"];
    try {
        const pairs = <[string, string][]>texts;
        print(pairs.length);
    } catch (e: any) {
        caught++;
    }

    assert(caught == 2, "casts not refused");
    const same = <string[]>texts;
    assert(same[0] == "a", "the array's own type");
    print("done.");
}
