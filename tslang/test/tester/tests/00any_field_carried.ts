// An `any` kept in a field, or carried through a call, is not boxed on every pass of a loop (#2500): the answers are
// Node's, in each memory model.
class Holder {
    v: any = 0;
    w: any = 0;
}

let g: any = 0;

export function fieldCounted(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) h.v = h.v + 1;
}

export function fieldNumber(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) h.v = h.v + 0.5;
}

export function fieldLeft(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) h.v = 2 + h.v;
}

function peek(h: Holder, depth: int): number {
    return depth == 0 ? <number>h.v : peek(h, depth - 1);
}

function poke(h: Holder, depth: int): void {
    if (depth == 0) h.v = 100; else poke(h, depth - 1);
}

// a call that reads the field on some passes
export function fieldRead(h: Holder, n: int): number {
    let seen = 0;
    for (let i = 0; i < n; i++) {
        h.v = h.v + 1;
        if (i % 4 == 3) seen += peek(h, 2);
    }

    return seen;
}

// a call that writes it
export function fieldWritten(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) {
        h.v = h.v + 1;
        if (i == 3) poke(h, 2);
    }
}

// the same object by another name
export function fieldTwoNames(a: Holder, b: Holder, n: int): number {
    let seen = 0;
    for (let i = 0; i < n; i++) {
        a.v = a.v + 1;
        seen += <number>b.v;
    }

    return seen;
}

export function fieldThrows(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) {
        h.v = h.v + 1;
        if (i == 3) throw "stop";
    }
}

export function fieldCaught(h: Holder, n: int): number {
    let caught = 0;
    for (let i = 0; i < n; i++) {
        try {
            h.v = h.v + 1;
            if (i % 3 == 0) throw "again";
        } catch (e) {
            caught += <number>h.v;
        }
    }

    return caught;
}

export function fieldLeftEarly(h: Holder, n: int): int {
    for (let i = 0; i < n; i++) {
        h.v = h.v + 1;
        if (h.v > 6) return i;
    }

    return -1;
}

export function fieldBroken(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) {
        h.v = h.v + 1;
        if (i == 4) break;
    }
}

export function fieldNested(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < 3; j++) h.v = h.v + 1;
        h.w = h.w + h.v;
    }
}

// the box of before is still what it was
export function fieldKept(h: Holder, n: int): number {
    let kept: any = h.v;
    for (let i = 0; i < n; i++) {
        h.v = h.v + 1;
        if (i == 2) kept = h.v;
    }

    return <number>kept;
}

export function fieldSwapped(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) {
        const t = h.v;
        h.v = h.w;
        h.w = t + 1;
    }
}

// a text on some passes: the helper for what is not a number
export function fieldText(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) h.v = h.v + (i == 2 ? <any>"s" : <any>1);
}

export function fieldFromText(h: Holder, n: int): void {
    for (let i = 0; i < n; i++) h.v = h.v + 1;
}

export function globalCounted(n: int): void {
    for (let i = 0; i < n; i++) g = g + 1;
}

// the variable stored into a field on every pass, and into an array
export function storedEach(h: Holder, x: any, n: int): any {
    for (let i = 0; i < n; i++) {
        x = x + 1;
        h.w = x;
    }

    return x;
}

export function storedSometimes(h: Holder, x: any, n: int): number {
    for (let i = 0; i < n; i++) {
        x = x + 1;
        if (i % 5 == 0) h.w = x;
    }

    return <number>x;
}

export function pushed(x: any, n: int): number {
    const all: any[] = [];
    for (let i = 0; i < n; i++) {
        x = x + 1;
        if (i % 2 == 0) all.push(x);
    }

    let sum = 0;
    for (const one of all) sum += <number>one;
    return sum + <number>x;
}

function sum(a: any, b: any): any {
    return a + b;
}

export function viaCall(n: int): number {
    let c: number = 0;
    for (let i: number = 0; i < n; i++) c += <number>sum(i, 2);
    return c;
}

export function viaCallText(n: int): string {
    let c: any = "";
    for (let i = 0; i < n; i++) c = sum(c, i % 2 == 0 ? <any>i : <any>"-");
    return <string>c;
}

export function counted(x: any, n: int): number {
    for (let i = 0; i < n; i++) x = x + 1;
    return <number>x;
}

export function countedGiven(x: any, n: int): any {
    for (let i = 0; i < n; i++) x = x + 1;
    return x;
}

export function flipped(a: any, b: any, n: int): number {
    for (let i = 0; i < n; i++) {
        const t = a;
        a = b + 1;
        b = t;
    }

    return <number>a * 1000 + <number>b;
}

function results(): string {
    let out = "";
    let h = new Holder();
    fieldCounted(h, 10); out += "" + h.v + "|";
    h.v = 1.5; fieldCounted(h, 3); out += "" + h.v + "|";
    fieldNumber(h, 5); out += "" + h.v + "|";
    fieldLeft(h, 4); out += "" + h.v + "|";
    h = new Holder();
    out += "" + fieldRead(h, 10) + " " + h.v + "|";
    h = new Holder();
    fieldWritten(h, 10); out += "" + h.v + "|";
    h = new Holder();
    out += "" + fieldTwoNames(h, h, 5) + " " + h.v + "|";
    out += "" + fieldTwoNames(h, new Holder(), 5) + " " + h.v + "|";
    h = new Holder();
    try { fieldThrows(h, 10); } catch (e) { out += "threw " + h.v + "|"; }
    h = new Holder();
    out += "" + fieldCaught(h, 7) + " " + h.v + "|";
    h = new Holder();
    out += "" + fieldLeftEarly(h, 100) + " " + h.v + "|";
    out += "" + fieldLeftEarly(new Holder(), 3) + "|";
    h = new Holder();
    fieldBroken(h, 100); out += "" + h.v + "|";
    h = new Holder();
    fieldNested(h, 4); out += "" + h.v + " " + h.w + "|";
    h = new Holder();
    out += "" + fieldKept(h, 6) + " " + h.v + "|";
    h = new Holder(); h.w = 10;
    fieldSwapped(h, 5); out += "" + h.v + " " + h.w + "|";
    h = new Holder();
    fieldText(h, 5); out += "" + h.v + "|";
    h = new Holder(); h.v = "a";
    fieldFromText(h, 3); out += "" + h.v + "|";
    h = new Holder(); h.v = undefined;
    fieldCounted(h, 2); out += "" + h.v + "|";
    h = new Holder(); h.v = null;
    fieldCounted(h, 2); out += "" + h.v + "|";
    h = new Holder(); h.v = true;
    fieldCounted(h, 2); out += "" + h.v + "|";
    globalCounted(7); out += "" + g + "|";
    g = "g"; globalCounted(2); out += "" + g + "|";
    h = new Holder();
    out += "" + storedEach(h, 0, 6) + " " + h.w + "|";
    out += "" + storedEach(h, "t", 2) + " " + h.w + "|";
    h = new Holder();
    out += "" + storedSometimes(h, 0.5, 12) + " " + h.w + "|";
    out += "" + pushed(0, 9) + "|";
    out += "" + viaCall(1000) + "|";
    out += viaCallText(6) + "|";
    out += "" + counted(0, 1000) + " " + counted(0.25, 4) + " " + counted("7", 0) + "|";
    out += "" + countedGiven(1, 3) + " " + countedGiven("q", 2) + "|";
    out += "" + flipped(1, 2, 7) + "|";
    return out;
}

function main() {
    const expected =
        "10|4.5|7|15|12 10|106|15 5|0 10|threw 4|12 7|6 7|-1|5|12 30|3 6|12 3|2s11|a111|NaN|2|3|7|g11|6 6|t11 t11|12.5 11.5|34|501500|0-2-4-|1000 4.25 7|4 q11|6004|";
    const got = results();
    if (got != expected) print(got);
    assert(got == expected, "any field carried");
    print("done.");
}
