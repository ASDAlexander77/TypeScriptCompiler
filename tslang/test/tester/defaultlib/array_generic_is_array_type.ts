// `Array<T>` is `T[]` (#2102): it was the library's class of that name, another type
interface S { items: Array<number>; }

function sum(a: Array<number>) {
    let s = 0;
    for (const v of a) s += v;
    return s;
}

function main() {
    let missing: Array<number> | undefined = undefined;
    const l = missing ?? [];
    l.push(4);
    l.push(5);
    assert(l.length == 2 && l[1] == 5, "?? [] of an Array<number>");

    const a: Array<number> = [1, 2];
    const b: number[] = a;
    assert(a === b, "one array, not two");
    b.push(9);
    assert(a.length == 3, "a push through the other name");
    assert(JSON.stringify(a) == "[1,2,9]", "its JSON");
    const s: S = { items: [1, 2] };
    assert(JSON.stringify(s) == '{"items":[1,2]}', "the JSON of a field of one");
    assert(sum([1, 2, 3]) == 6 && sum(a) == 12, "given a literal and a variable");
    assert(new Array<number>(3).length == 3, "new Array<T>(n)");
    print("done.");
}

main();
