// A field, or an element of a tuple, narrowed by a test and then given another value (#2670, #2676, #2679)

type NumberOrText = { p: number | string };

function kindOf(v: number | string): string {
    return typeof v === "string" ? "string" : "number";
}

function straight(o: NumberOrText): string {
    if (typeof o.p === "string") {
        o.p = 5;
        return kindOf(o.p);
    }

    return "none";
}

function inBranch(o: NumberOrText, c: boolean): string {
    if (typeof o.p === "string") {
        if (c) {
            o.p = 7;
        }

        return kindOf(o.p);
    }

    return "none";
}

function inLoop(o: NumberOrText): string {
    let r = "";
    if (typeof o.p === "string") {
        for (let i = 0; i < 2; i++) {
            r += kindOf(o.p) + ";";
            o.p = 7;
        }
    }

    return r;
}


type Outer = { a: NumberOrText };

function onTheWay(o: Outer): string {
    if (typeof o.a.p === "string") {
        o.a = { p: 9 };
        return kindOf(o.a.p);
    }

    return "none";
}

function theObject(o: NumberOrText, other: NumberOrText): string {
    if (typeof o.p === "string") {
        o = other;
        return kindOf(o.p);
    }

    return "none";
}

function compound(o: NumberOrText): number {
    if (typeof o.p === "number") {
        o.p += 1;
        o.p++;
        return o.p * 2;
    }

    return 0;
}

class Holder {
    p: number[] | string | null = null;

    lengths(): number {
        let r = 0;
        if (this.p === null) {
            this.p = "abc";
            r += this.p.length;
        }

        if (typeof this.p === "string") {
            this.p = [1, 2];
            r += this.p.length * 10;
        }

        return r;
    }
}

function nullThenGiven(o: { p: { x: number } | null }): number {
    if (o.p !== null) {
        o.p = null;
    }

    if (o.p === null) {
        o.p = { x: 4 };
        return o.p.x;
    }

    return 0;
}

// ...and an element of a tuple

function elementOfTuple(l: [number, [number, string] | null]): string {
    if (l[1] !== null) {
        return l[1][1];
    }

    return "";
}

function elementByTypeof(l: [number, string | number[]]): number {
    if (typeof l[1] === "string") {
        return l[1].length;
    }

    return l[1][0];
}

function elementSkipped(l: [number, [number, string] | null][]): string {
    let s = "";
    for (const e of l) {
        if (e[1] === null) {
            continue;
        }

        s += e[1][1];
    }

    return s;
}

function elementWritten(): string {
    let l: [number, number | string] = [1, "a"];
    let r = "";
    if (typeof l[1] === "string") {
        r += l[1].length;
        l[1] = 5;
        r += kindOf(l[1]);
    }

    return r;
}

function elementOfArray(l: (number | string)[]): number {
    if (typeof l[1] === "string") {
        const n = l[1].length;
        l[1] = 7;
        return n * 10 + l[1];
    }

    return typeof l[0] === "number" ? l[0] : 0;
}

// a test of `a.b?.c` says of `a.b.c`
type Maybe = { b?: { c: number | null } };

function ofChain(a: Maybe): number {
    if (a.b?.c) {
        return a.b.c + 1;
    }

    return typeof a.b?.c === "number" ? a.b.c - 1 : -5;
}

function ofNonNull(a: { b: { c: number | string } }): number {
    if (typeof a.b!.c === "string") {
        return a.b.c.length;
    }

    return a.b.c + 1;
}

function main() {
    assert(straight({ p: "a" }) == "number", "straight");
    assert(inBranch({ p: "a" }, false) == "string", "in a branch not taken");
    assert(inBranch({ p: "a" }, true) == "number", "in a branch");
    assert(inLoop({ p: "a" }) == "string;number;", "in a loop");
    assert(onTheWay({ a: { p: "a" } }) == "number", "an object on the way");
    assert(theObject({ p: "a" }, { p: 3 }) == "number", "the object");
    assert(compound({ p: 3 }) == 10, "compound");
    assert(new Holder().lengths() == 23, "a field of this");
    assert(nullThenGiven({ p: { x: 1 } }) == 4, "null, then given");
    assert(elementOfTuple([1, [2, "z"]]) == "z" && elementOfTuple([1, null]) == "", "an element");
    assert(elementByTypeof([1, "abc"]) == 3 && elementByTypeof([1, [9]]) == 9, "an element by typeof");
    assert(elementSkipped([[1, [2, "z"]], [2, null], [3, [4, "y"]]]) == "zy", "elements");
    assert(elementWritten() == "1number", "an element written");
    assert(elementOfArray([1, "abc"]) == 37 && elementOfArray([4, 5]) == 4, "an element of an array");
    assert(ofChain({}) == -5 && ofChain({ b: { c: 4 } }) == 5 && ofChain({ b: { c: 0 } }) == -1 && ofChain({ b: { c: null } }) == -5, "a chain");
    assert(ofNonNull({ b: { c: "abc" } }) == 3 && ofNonNull({ b: { c: 7 } }) == 8, "a non-null");
    print("done.");
}

main();
