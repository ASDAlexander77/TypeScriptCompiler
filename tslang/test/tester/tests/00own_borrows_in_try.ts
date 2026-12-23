// -mm=own: a local declared in a `try`, a `catch` or a `finally` borrows as one declared outside does (#2416): a second
// name of it, a list walk, one given another borrow, one read after what it borrows from is replaced
type int = TypeOf<1>;
class Item {
    v: int; m: int[] = [7, 8]; next: Item | null = null;
    constructor(v: int) { this.v = v; }
    same() { return this.m; }
    replace() { this.m = [30, 31]; }
}

function thrower(b: boolean) { if (b) throw 1; return 1; }

// blocks of the same size as what a wrong release would free, so a freed read shows 77
function churn() {
    const all: int[][] = [];
    for (let i = 0; i < 3000; i++) { const c: int[] = []; c.push(77); c.push(77); all.push(c); }
    assert(all.length == 3000);
}

function secondName(os: Item[]) {
    try {
        const y = os[0].m; const x = y;
        const p = os[1]; const q = p; const r = q;
        const c = os[0].same(); const d = c;
        churn();
        assert(x[0] == 7 && y[1] == 8 && r.v == 2 && r.m[0] == 7 && d[0] == 7);
    } catch (e) { assert(false, "secondName"); }
}

function walk(head: Item) {
    let s = 0;
    try {
        let p: Item | null = head;
        while (p) { const e = p; s += e.v; churn(); p = e.next; }
        for (let o = head.next; o; o = o.next) { s += o.v * 10; }
    } catch (e) { assert(false, "walk"); }
    return s;
}

function walkThrows(head: Item) {
    let s = 0;
    try {
        let p: Item | null = head;
        while (p) { const e = p; s += e.v; thrower(e.v == 2); p = e.next; }
    } catch (e) { s += 100; }
    return s;
}

function assigned(os: Item[], n: int) {
    try {
        let y = os[0].m;
        if (n > 1) { y = os[1].m; }
        const x = y;
        let z = os[0].same();
        assert(z[0] == 7);
        z = os[1].m;
        churn();
        assert(x[0] == 7 && z[1] == 8);
    } catch (e) { assert(false, "assigned"); }
}

// used after what it borrows is replaced: it holds a reference of its own
function replaced(os: Item[]) {
    let s = 0;
    for (let i = 0; i < 2; i++) {
        try {
            const y = os[i].m; const x = y;
            os[i].replace();
            churn();
            s += x[0] + y[1];
            thrower(i == 1);
        } catch (e) { s += 1000; }
    }
    return s;
}

function inCatchAndFinally(os: Item[]) {
    let s = 0;
    try { thrower(true); } catch (e) { const y = os[0].m; const x = y; churn(); s += x[0]; } finally { const y = os[1].m; const x = y; churn(); s += x[1]; }
    try { try { const y = os[0].m; const x = y; thrower(true); s += x[0]; } finally { churn(); } } catch (e) { s += 100; }
    return s;
}

function main() {
    const head = new Item(1);
    head.next = new Item(2);
    head.next!.next = new Item(3);
    const os: Item[] = [];
    os.push(new Item(1)); os.push(new Item(2));
    secondName(os);
    assert(walk(head) == 6 + 50);
    assert(walkThrows(head) == 103);
    assigned(os, 1); assigned(os, 2);
    assert(inCatchAndFinally(os) == 115);
    assert(replaced(os) == 1030);
    churn();
    assert(os[0].m[0] == 30 && os[1].m[1] == 31 && head.m[0] == 7 && head.next!.m[1] == 8);
    print("done.");
}
main();
