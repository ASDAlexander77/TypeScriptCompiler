// `v as { d: string }` of a `number | { d: string }`: the object member, as a borrow of the union (-mm=own: 20780
// named the compiler's cast helper, whose number path cast the number's bits to an object, #2075)
function main() {
    const v: number | { d: string } = { d: "deep" };
    const o = v as { d: string };
    assert(o.d == "deep", "a local");

    const arr: (number | { d: string })[] = [1, { d: "e" }];
    assert((arr[1] as { d: string }).d == "e", "an element");

    print("done.");
}
