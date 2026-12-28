// A local a function returns on some ways out only is given back on the others: by a call in the same `try` that throws, by
// a `return` of something else, by the other side of a `?:`; and a generator's local by a call in front of its `yield` that
// throws (#2643). The sanitizer runs of it find what is lost, and what is given back too early.

let n = 0;

class Box {
    public t: string;
    constructor(i: number) { this.t = "v" + i; }
}

class Named {
    constructor(private i: number) { }
    get name(): string { return "g" + this.i; }
}

function s(i: number): string { return "x" + i; }

function risky(i: number) {
    if (i % 2 == 1) throw i;
}

// ---- a call in the `try` throws ----

function returnedFromTry(i: number): string {
    try {
        const o = s(i);
        risky(i);
        return o;
    } catch {
        return "c";
    }
}

function letReturnedFromTry(i: number): Box {
    try {
        let o = new Box(i);
        risky(i);
        return o;
    } catch {
        return new Box(-1);
    }
}

function toOuterLocal(i: number): string {
    let r = "none";
    try {
        const o = s(i);
        risky(i);
        r = o;
    } catch {
        r = r + "c";
    }

    return r;
}

function pastFinally(i: number): string {
    const o = s(i);
    try {
        risky(i);
        return o;
    } finally {
        n++;
    }
}

function returnedByCatchToo(i: number): string {
    const o = s(i);
    try {
        risky(i);
        return o;
    } catch {
        return o + "c";
    }
}

function nestedTry(i: number): string {
    try {
        const o = s(i);
        try {
            const p = s(i + 1);
            risky(i);
            return p;
        } catch {
            risky(i + (i % 3 == 0 ? 0 : 1));
            return o;
        }
    } catch {
        return "outer";
    }
}

function inLoop(i: number): string {
    for (let j = 0; j < 4; j++) {
        try {
            const o = s(i + j);
            risky(i + j);
            return o;
        } catch {
            n++;
        }
    }

    return "never";
}

// ---- a `return` of something else ----

function returnedFirst(i: number): string {
    const o = s(i);
    if (i % 2) return o;
    return "c";
}

function returnedLast(i: number): string {
    const o = s(i);
    if (i % 2) return "c";
    return o;
}

function objectOrNull(i: number): Box | null {
    const o = new Box(i);
    if (i % 2) return o;
    return null;
}

function literalOrOther(i: number): { t: string } {
    const o = { t: s(i) };
    if (i % 2) return o;
    return { t: "" };
}

function fromSwitch(i: number): string {
    const o = "w" + i;
    switch (i % 4) {
        case 0: return o;
        case 1: return "one";
        case 2: return o + "!";
    }

    return "three";
}

function fromLoop(i: number): string {
    let r = "";
    for (let j = 0; j < 3; j++) {
        const o = s(j);
        if (j == i) return o;
        if (j == 2) break;
        if (j == 0) continue;
        r += o;
    }

    return r;
}

function throughFinally(i: number): string {
    const o = s(i);
    try {
        if (i % 2) return o;
        return "c";
    } finally {
        n += o.length;
    }
}

function objectThroughFinally(i: number): Box {
    const o = new Box(i);
    try {
        if (i % 2) return o;
        return new Box(-1);
    } finally {
        n++;
    }
}

function returnedOrThrown(i: number): string {
    const o = s(i);
    if (i == 1) return o;
    if (i == 2) throw i;
    return o + "d";
}

function keptAndReturned(i: number): string {
    const o = s(i);
    if (i % 2) {
        const a = [o, o];
        return a[1];
    }

    if (i == 2) return o;
    return "c";
}

function twoLocals(i: number): string {
    const o = s(i);
    const p = s(i + 1);
    if (i % 2) return o;
    return p;
}

function everyWay(i: number): string {
    const o = s(i);
    if (i % 2) return o;
    return o;
}

function fromGetter(i: number): string {
    const o = new Named(i).name;
    if (i % 2) return o;
    return "c";
}

function textReturnedLast(i: number): string {
    const o = "w" + i;
    if (i % 2) return "c";
    return o;
}

// ---- a `throw` of it, which takes it as a `return` does ----

function thrownOrNot(i: number): string {
    const o = new Box(i);
    if (i % 2) throw o;
    return "none";
}

function thrownOrReturned(i: number): Box {
    const o = new Box(i);
    if (i == 1) throw o;
    if (i == 2) return o;
    return new Box(-1);
}

function make(i: number): Box { return new Box(i); }

function madeThrownOrReturned(i: number): Box {
    const o = make(i);
    if (i % 2) throw o;
    return o;
}

function thrownByCatch(i: number): Box {
    const o = new Box(i);
    try {
        risky(i);
    } catch {
        if (i == 1) throw o;
    }

    return o;
}

function textThrown(i: number): string {
    const o = "w" + i;
    if (i % 2) throw o;
    return "none";
}

function boxOf(g: () => Box | string): string {
    try {
        const r = g();
        return typeof r == "string" ? r : r.t;
    } catch (e: Box) {
        const other = new Box(100);
        return "thrown " + e.t;
    }
}

function textOf(g: () => string): string {
    try {
        return g();
    } catch (e: string) {
        const other = "w" + 100;
        return "thrown " + e;
    }
}

// ---- a `?:` ----

function chosen(i: number): string {
    const o = s(i);
    return i % 2 ? o : "c";
}

function chosenText(i: number): string {
    const o = "w" + i;
    return i % 2 ? o : "c";
}

function chosenTwice(i: number): string {
    const o = s(i);
    return i == 1 ? o : i == 2 ? o : "c";
}

function chosenOfTwo(i: number): string {
    const o = s(i), p = s(i + 1);
    return i == 1 ? o : i == 2 ? p : "c";
}

function chosenAndRead(i: number): string {
    const o = s(i);
    const r = i % 2 ? o : "c";
    return r + o.length;
}

function chosenInLoop(i: number): string {
    let r = "";
    for (let j = 0; j < 3; j++) {
        const o = s(i + j);
        r = (i + j) % 2 ? o : "c";
    }

    return r;
}

function chosenField(i: number): Box {
    const b = new Box(i);
    const o = s(i);
    b.t = i % 2 ? o : "c";
    return b;
}

// ---- a generator's local ----

function* yieldsText(i: number) {
    const r: string = s(i);
    risky(i);
    yield r;
}

function* yieldsObject(i: number) {
    const r = new Box(i);
    risky(i);
    yield r;
}

function* yieldsInLoop(i: number) {
    for (let j = 0; j < 3; j++) {
        const r = s(i + j);
        risky(i + j);
        yield r;
    }
}

function* yieldsAssigned(i: number) {
    let r = s(i);
    risky(i);
    r = s(i + 2);
    risky(i + (i == 2 ? 1 : 0));
    yield r;
}

function* yieldsChosen(i: number) {
    const r = i > 1 ? s(i) : "c";
    risky(i);
    yield r;
}

function collect(g: () => string): string {
    try {
        return g();
    } catch (e: number) {
        return "thrown " + e;
    }
}

function texts(i: number): string {
    let r = "";
    for (const x of yieldsText(i)) r += x;
    return r;
}

function objects(i: number): string {
    let r = "";
    for (const x of yieldsObject(i)) r += x.t;
    return r;
}

function loops(i: number): string {
    let r = "";
    for (const x of yieldsInLoop(i)) r += x;
    return r;
}

function assigned(i: number): string {
    let r = "";
    for (const x of yieldsAssigned(i)) r += x;
    return r;
}

function chosenYield(i: number): string {
    let r = "";
    for (const x of yieldsChosen(i)) r += x;
    return r;
}

function check(what: string, got: string, expected: string) {
    if (got != expected) {
        print("FAILED", what, got, "instead of", expected);
        assert(false, what);
    }
}

function round(i: number) {
    const odd = i % 2 == 1;
    check("returnedFromTry", returnedFromTry(i), odd ? "c" : "x" + i);
    check("letReturnedFromTry", letReturnedFromTry(i).t, odd ? "v-1" : "v" + i);
    check("toOuterLocal", toOuterLocal(i), odd ? "nonec" : "x" + i);
    check("pastFinally", collect(() => pastFinally(i)), odd ? "thrown " + i : "x" + i);
    check("returnedByCatchToo", returnedByCatchToo(i), odd ? "x" + i + "c" : "x" + i);
    check("nestedTry", nestedTry(i), !odd ? "x" + (i + 1) : i % 3 == 0 ? "outer" : "x" + i);
    check("inLoop", inLoop(i), "x" + (odd ? i + 1 : i));

    check("returnedFirst", returnedFirst(i), odd ? "x" + i : "c");
    check("returnedLast", returnedLast(i), odd ? "c" : "x" + i);
    const b = objectOrNull(i);
    check("objectOrNull", b ? b.t : "null", odd ? "v" + i : "null");
    check("literalOrOther", literalOrOther(i).t, odd ? "x" + i : "");
    check("fromSwitch", fromSwitch(i), i == 0 ? "w0" : i == 1 ? "one" : i == 2 ? "w2!" : "three");
    check("fromLoop", fromLoop(i), i < 3 ? "x" + i : "x1");
    check("throughFinally", throughFinally(i), odd ? "x" + i : "c");
    check("objectThroughFinally", objectThroughFinally(i).t, odd ? "v" + i : "v-1");
    check("returnedOrThrown", collect(() => returnedOrThrown(i)), i == 1 ? "x1" : i == 2 ? "thrown 2" : "x" + i + "d");
    check("keptAndReturned", keptAndReturned(i), odd || i == 2 ? "x" + i : "c");
    check("twoLocals", twoLocals(i), "x" + (odd ? i : i + 1));
    check("everyWay", everyWay(i), "x" + i);
    check("fromGetter", fromGetter(i), odd ? "g" + i : "c");

    check("textReturnedLast", textReturnedLast(i), odd ? "c" : "w" + i);
    check("thrownOrNot", boxOf(() => thrownOrNot(i)), odd ? "thrown v" + i : "none");
    check("thrownOrReturned", boxOf(() => thrownOrReturned(i)), i == 1 ? "thrown v1" : i == 2 ? "v2" : "v-1");
    check("madeThrownOrReturned", boxOf(() => madeThrownOrReturned(i)), (odd ? "thrown v" : "v") + i);
    check("thrownByCatch", boxOf(() => thrownByCatch(i)), (i == 1 ? "thrown v" : "v") + i);
    check("textThrown", textOf(() => textThrown(i)), odd ? "thrown w" + i : "none");

    check("chosen", chosen(i), odd ? "x" + i : "c");
    check("chosenText", chosenText(i), odd ? "w" + i : "c");
    check("chosenTwice", chosenTwice(i), i == 1 || i == 2 ? "x" + i : "c");
    check("chosenOfTwo", chosenOfTwo(i), i == 1 ? "x1" : i == 2 ? "x3" : "c");
    check("chosenAndRead", chosenAndRead(i), odd ? "x" + i + "2" : "c2");
    check("chosenInLoop", chosenInLoop(i), odd ? "x" + (i + 2) : "c");
    check("chosenField", chosenField(i).t, odd ? "x" + i : "c");

    check("texts", collect(() => texts(i)), odd ? "thrown " + i : "x" + i);
    check("objects", collect(() => objects(i)), odd ? "thrown " + i : "v" + i);
    check("loops", collect(() => loops(i)), "thrown " + (odd ? i : i + 1));
    check("assigned", collect(() => assigned(i)), odd ? "thrown " + i : i == 2 ? "thrown 3" : "x" + (i + 2));
    check("chosenYield", collect(() => chosenYield(i)), odd ? "thrown " + i : i > 1 ? "x" + i : "c");
}

function main() {
    for (let k = 0; k < 3; k++) {
        for (let i = 0; i < 4; i++) round(i);
    }

    print("done.");
}
