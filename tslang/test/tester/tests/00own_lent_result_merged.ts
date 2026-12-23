// -mm=own: a conditional of a call's lent result (`t.get()` returns `this.l`) and any other value - a field, a parameter,
// a local, a fresh value, another way of such a conditional (#2417). The lent result takes a reference of its own there;
// with --own-fallback=count the merge was released once too often in a loop and crashed (#2419)
type int = TypeOf<1>;
class M { a: int[] = [7, 8]; }
class T {
    l: M; l2: M;
    constructor() { this.l = new M(); this.l2 = new M(); }
    get() { return this.l; }
    set() { this.l = new M(); this.l.a[0] = 30; }
}

function id(m: M) { return m; }

function churn() {
    const ms: M[] = [];
    for (let i = 0; i < 500; i++) { const m = new M(); m.a[0] = 77; m.a[1] = 77; ms.push(m); }
    assert(ms.length == 500);
}

function merged(t: T, p: M, n: int) {
    for (let i = 0; i < 4; i++) {
        const q = new M();
        const c = (n + i) % 2 == 0;
        const a = c ? t.l2 : t.get();
        const b = c ? id(t.l) : p;
        const d = c ? new M() : t.get();
        const e = c ? t.get() : q;
        const f = i == 0 ? t.l : i == 1 ? t.get() : i == 2 ? new M() : p;
        const g = c ? p : t.get();
        const h = g;
        churn();
        assert(a.a[0] == 7 && b.a[1] == 8 && d.a[0] == 7 && e.a[1] == 8 && f.a[0] == 7 && h.a[0] == 7);
        assert((c ? t.get() : t.l2).a[1] == 8);
    }
}

function inTry(t: T, p: M, n: int) {
    let s = 0;
    for (let i = 0; i < 4; i++) {
        try {
            const a = (n + i) % 2 == 0 ? t.get() : p;
            churn();
            s += a.a[0];
            if (i == 3) throw 1;
        } catch (e) { s += 100; }
    }
    return s;
}

function make(t: T, n: int) { return n > 0 ? t.get() : new M(); }

// kept where what it borrowed from is given another value: it is an owner
function outlives(n: int) {
    const t = new T();
    const ks: M[] = [];
    const y = n > 0 ? t.get() : t.l2;
    ks.push(n > 0 ? t.get() : new M());
    const r = make(t, n);
    t.set();
    churn();
    assert(y.a[0] == 7 && ks[0].a[1] == 8 && r.a[0] == 7 && t.l.a[0] == 30);
}

function main() {
    const t = new T(); const p = new M();
    merged(t, p, 0); merged(t, p, 1);
    assert(inTry(t, p, 0) == 128 && inTry(t, p, 1) == 128);
    outlives(0); outlives(1);
    churn();
    assert(t.l.a[0] == 7 && t.l2.a[1] == 8 && p.a[0] == 7);
    print("done.");
}
main();
