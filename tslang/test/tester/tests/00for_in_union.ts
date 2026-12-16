// #1569: `for...in` of an object of one of several shapes walks the fields of the shape it is, in its order
function keys(o: { a: number, b: number } | { b: number, a: number, c: string }): string {
    let r = "";
    for (const k in o) {
        r += k;
    }

    return r;
}

function first(list: ({ x: number } | { y: string } | { z: boolean, y: string })[]): string {
    let r = "";
    for (const o of list) {
        for (const k in o) {
            if (k == "z") continue;
            r += `${k}=${o[k]};`;
            if (k == "x") break;
        }
    }

    return r;
}

function found(o: { x: number } | { y: string }): string {
    for (const k in o) {
        return k;
    }

    return "none";
}

class Holder { o: { x: number } | { y: string } = { y: "v" }; }

function main() {
    assert(keys({ a: 1, b: 2 }) == "ab", "a shape");
    assert(keys({ b: 1, a: 2, c: "s" }) == "bac", "in its order");
    assert(first([{ x: 1 }, { y: "s" }, { z: true, y: "t" }]) == "x=1;y=s;y=t;", "each element's fields");
    assert(found({ y: "q" }) == "y" && found({ x: 1 }) == "x", "a return");
    const h = new Holder();
    let r = "";
    for (const k in h.o) r += k;
    assert(r == "y", "a field");
    const shapes: ({ x: number } | { y: string, z: number })[] = [{ x: 1 }, { y: "s", z: 2 }];
    assert(Object.keys(shapes[0]).length == 1 && Object.keys(shapes[1])[1] == "z", "Object.keys");
    print("done.");
}
