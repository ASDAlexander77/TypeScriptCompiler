// not own: -mm=own reads no `any` by key, and an object in one made a string is "Can't cast from any type" there
// What an `any` holds made a string, by its `typeof` at run time, in String()'s form (user ruling 2026-11-30): an
// object "[object Object]", an array its elements joined by ",". It threw "Can't cast from any type".
function main() {
    const o: any = { v: 1 };
    assert("" + o == "[object Object]", "an object in any");
    const xs: any[] = [{ v: 1 }, 2, "s"];
    const x0: any = xs;
    assert("" + x0 == "[object Object],2,s", "an array of objects in any");
    const n: any = 2.5;
    assert("" + n == "2.5", "a number in any");

    print("done.");
}
