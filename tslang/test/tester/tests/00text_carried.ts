// A text carried round a loop with a piece joined to it in each pass, under the collector (#2494): an append to an
// object's field in a method called from the loop, or with a call between the read and the store. Each append copied
// the whole text. Where nothing holds the text but the loop, the piece is written into the room its block has.

class Named {
    name: string = "";
    add(t: string): void { this.name += t; }
}

// grown in place
export function viaMethod(n: int): string { const o = new Named(); for (let i = 0; i < n; i++) o.add("ab"); return o.name; }
function piece(i: int): string { return i % 2 == 0 ? "ev" : "odd"; }
export function withCall(n: int): string { const o = new Named(); for (let i = 0; i < n; i++) o.name += piece(i); return o.name; }
export function twice(n: int): string { const o = new Named(); for (let i = 0; i < n; i++) { o.add("a"); o.add("bc"); } return o.name; }
export function sometimes(n: int): string { const o = new Named(); for (let i = 0; i < n; i++) { if (i % 3 != 1) o.add("x"); } return o.name; }
export function eitherWay(n: int): string {
    const o = new Named();
    for (let i = 0; i < n; i++) { if (i % 2 == 0) o.add("e"); else o.add("od"); }
    return o.name;
}

export function nested(n: int): string {
    const o = new Named();
    for (let i = 0; i < n; i++) for (let j = 0; j < 2; j++) o.add("n");
    return o.name;
}

export function itself(n: int): string { const o = new Named(); o.add("ab"); for (let i = 0; i < n; i++) o.add(o.name); return o.name; }
// (its characters read again after they are in the longer text, which may be where they were)
export function twiceItself(n: int): string {
    const o = new Named();
    o.add("a");
    for (let i = 0; i < n; i++) { o.name = o.name + "-" + o.name; if (i % 2 == 0) o.add("+"); }
    return o.name;
}

export function lengths(n: int): number {
    const o = new Named();
    let sum = 0;
    for (let i = 0; i < n; i++) { o.add("q"); sum += o.name.length; }
    return sum;
}

export function untilLong(): string { const o = new Named(); for (;;) { o.add("abc"); if (o.name.length > 10) break; } return o.name; }
export function more(t: string, n: int): string { const o = new Named(); o.name = t; for (let i = 0; i < n; i++) o.add("+"); return o.name; }

// left as they are: the text of a pass before is read after the append, or is held somewhere else
export function readBefore(n: int): number {
    const o = new Named();
    let wrong = 0;
    for (let i = 0; i < n; i++) { const before = o.name; o.add("x"); if (before.length != i) wrong++; }
    return wrong;
}

export function heldOver(n: int): number {
    const o = new Named();
    let held = "";
    let wrong = 0;
    for (let i = 0; i < n; i++) { if (held.length != (i > 0 ? i - 1 : 0)) wrong++; held = o.name; o.add("x"); }
    return wrong;
}

export function kept(n: int): number {
    const o = new Named();
    const all: string[] = [];
    for (let i = 0; i < n; i++) { o.add("k"); all.push(o.name); }
    let lengths = 0;
    for (let i = 0; i < all.length; i++) lengths = lengths * 10 + all[i].length;
    return lengths;
}
export function restarted(n: int): string {
    const o = new Named();
    for (let i = 0; i < n; i++) { if (i % 4 == 3) o.name = "|"; o.add("r"); }
    return o.name;
}

function main() {
    assert(viaMethod(0) == "" && viaMethod(1) == "ab" && viaMethod(3) == "ababab", "viaMethod");
    assert(viaMethod(5000).length == 10000, "viaMethod, long");
    assert(withCall(5) == "evoddevoddev", "withCall");
    assert(withCall(3000).length == 7500, "withCall, long");
    assert(twice(3) == "abcabcabc" && twice(2000).length == 6000, "twice");
    assert(sometimes(7) == "xxxxx" && sometimes(3000).length == 2000, "sometimes");
    assert(eitherWay(5) == "eodeode", "either way");
    assert(nested(3) == "nnnnnn" && nested(1000).length == 2000, "nested");
    assert(itself(3) == "abababababababab", "itself");
    assert(itself(16).length == 131072 && itself(16) == itself(15) + itself(15), "itself, long");
    assert(twiceItself(3) == "a-a+-a-a+-a-a+-a-a++", "around itself " + twiceItself(3));
    assert(lengths(100) == 5050, "lengths");
    assert(untilLong() == "abcabcabcabc", "until long");

    // a text given to the loop is not the loop's to grow
    const given = viaMethod(4);
    const longer = more(given, 3);
    assert(given == "abababab" && longer == "abababab+++", "more");
    const again = more(given, 2);
    assert(given == "abababab" && again == "abababab++" && longer == "abababab+++", "more, again");

    assert(readBefore(50) == 0, "read before");
    assert(heldOver(50) == 0, "held over");
    assert(kept(6) == 123456, "kept");
    assert(restarted(10) == "|rrr", "restarted");

    print("done.");
}
