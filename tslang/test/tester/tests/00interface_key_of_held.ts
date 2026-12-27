// `v[key]` of an interface value, with a key that is any string: the key of the object the value holds, which may
// have keys the interface does not declare - `for (const key in v)` walks them (#2600). Read among the interface's
// own fields, such a key was undefined.

interface R {
    id: number;
    name: string;
}

class Impl implements R {
    id = 4;
    name = "c";
    more = [1, 2];
}

function kinds<T>(v: T): string {
    let s = "";
    for (const key in v) {
        s += key + "=" + (typeof v[key]) + ";";
    }

    return s;
}

// (not named `read`: on Linux a program's function of that name takes the place of the C library's)
function keyOf(v: R, key: string): any {
    return v[key];
}

function main() {
    const wide = { name: "b", id: 2, extra: true };
    const r: R = wide;
    assert(kinds(r) == "name=string;id=number;extra=boolean;", "an object with more keys");

    const exact: R = { id: 1, name: "a" };
    assert(kinds(exact) == "id=number;name=string;", "the interface's own keys");

    assert(keyOf(r, "extra") === true);
    assert(keyOf(r, "id") === 2);
    assert(keyOf(r, "name") === "b");
    assert(keyOf(r, "none") === undefined, "a key the object has not");
    assert(keyOf(exact, "extra") === undefined);

    const impl: R = new Impl();
    assert(keyOf(impl, "id") === 4);
    assert(kinds(impl) == "id=number;name=string;more=array;", "a class object");

    // a key that is a literal, or one of the interface's names, is still the field by its type
    const n: number = r["id"];
    const k: keyof R = "name";
    assert(n == 2 && r[k] == "b");

    print("done.");
}

main();
