// -mm=own: an `any` given to a `T | null` is what it holds, null, or - laid out as another type, which own does not convert -
// a TypeError. It was read as it lay, a crash

class N { s = 3; }
type P = { n: number };
type Q = { n: number; s: string[] };

function classes(i: number) {
    const a: any = new N();
    const n = <N | null>a;
    assert(n!.s == 3, "a class");
    const none: any = null;
    assert(<N | null>none == null, "no object of it");
}

function objects(i: number) {
    const q: Q = { n: i, s: ["a" + i] };
    const a: any = q;
    const n = <Q | null>a;
    assert(n!.n == i && n!.s[0] == "a" + i, "an object");
}

function arrays(i: number) {
    const a: any = ["x" + i, "b"];
    const n = <string[] | null>a;
    assert(n![0] == "x" + i, "an array");
    const none: any = null;
    assert(<string[] | null>none == null, "no array");
}

function notOfClass(i: number) {
    const a: any = "x" + i;
    const n = <N | null>a;
}

function otherLayout(i: number) {
    const a: any = { n: i };
    const n = <P | null>a;
}

function otherElements(i: number) {
    const a: any = [{ v: "a" + i, next: null }];
    const l: { v: string; next: P | null }[] = a;
}

function throws(f: (i: number) => void) {
    try {
        f(1);
    } catch (e) {
        return true;
    }
    return false;
}

function main() {
    for (let i = 0; i < 3; i++) {
        classes(i);
        objects(i);
        arrays(i);
    }

    assert(throws(notOfClass), "a string is no N");
    assert(throws(otherLayout), "an integer field for a number");
    assert(throws(otherElements), "elements of another layout");
}

main();
print("done.");
