// --check-reads: an array element read outside the array is a RangeError a program can catch, in every kind of place
class Box { constructor(public name: string) { } }
type Tok = { kind: "num"; v: number } | { kind: "op"; op: string };

function said(f: () => void): string {
    try { f(); return "nothing"; }
    catch (e) { return e instanceof RangeError ? e.message : "another error"; }
}

function numberAt(a: number[], i: number): number { return a[i]; }
function textAt(a: string[], i: number): string { return a[i]; }
function boxAt(a: Box[], i: number): string { return a[i].name; }

function opAt(t: Tok[], i: number): string {
    const k = t[i];
    return k.kind === "op" ? k.op : "";
}

// what the frame holds when the check throws is given back, and the finally runs
function held(a: string[], i: number): string {
    const before = "before " + i;
    let log = "";
    try {
        const own = new Box("own" + i);
        log = own.name + a[i];
    } catch (e) {
        log = "caught " + before;
    } finally {
        log += " finally";
    }
    return log;
}

function sumTo(a: number[], n: number): number {
    let s: number = 0;
    for (let i = 0; i < n; i++) s += a[i];
    return s;
}

function main() {
    const n = [1.5, 2.5, 3.5];
    console.log(numberAt(n, 2), said(() => { numberAt(n, 3); }));
    console.log(said(() => { numberAt(n, -1); }));
    console.log(said(() => { numberAt([], 0); }));
    const texts = ["a", "b"];
    const boxes = [new Box("x")];
    const toks: Tok[] = [{ kind: "num", v: 1 }, { kind: "op", op: "+" }];
    console.log(textAt(texts, 1) + "!");
    console.log(said(() => { textAt(texts, 2); }));
    console.log(boxAt(boxes, 0) + "!");
    console.log(said(() => { boxAt(boxes, 5); }));
    console.log(opAt(toks, 1) + "!");
    console.log(said(() => { opAt(toks, 2); }));
    console.log(held(["q"], 0));
    console.log(held(["q"], 1));
    console.log(sumTo(n, 3), said(() => { sumTo(n, 4); }));

    // += reads, = does not
    const w = [1, 2];
    console.log(said(() => { w[5] += 1; }), w.length);
    w[2] = 3;
    console.log(w.length, w[2]);

    // the library's own methods are asked for what may be missing
    console.log(n.at(7) === undefined, n.map(v => v * 2).join(), n.indexOf(3.5), [...n].reverse()[0], n.slice(1, 9).length);
    let caught = 0;
    for (let i = 0; i < 2000; i++) { if (held(["q" + i], i % 2).startsWith("caught")) caught++; }
    console.log(caught);
    console.log("done.");
}
main();
