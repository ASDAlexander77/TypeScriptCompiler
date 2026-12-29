// A place a test narrowed holds a value of another type after a call (#2678): a TypeError where it is read as the type it
// had, and a test sees what it holds now.
class D { v = 1; }
class E { w = 2; }
class O {
    p: D | null = new D();
    q: number | string = "s";
    r?: number = 1;
    c: D | E = new D();
    get clears(): number { this.p = null; return 1; }
}
function change(o: O) { o.p = null; o.q = 7; o.r = undefined; o.c = new E(); }

let threw = 0;
function nullRead() { const o = new O(); try { if (o.p !== null) { change(o); assert(o.p.v == 1); } } catch (e) { threw++; } }
function unionRead() { const o = new O(); try { if (typeof o.q === "string") { change(o); assert(o.q.length == 1); } } catch (e) { threw++; } }
function optionalRead() { const o = new O(); try { if (o.r !== undefined) { change(o); assert(o.r + 1 == 2); } } catch (e) { threw++; } }
function classRead() { const o = new O(); try { if (o.c instanceof D) { change(o); assert(o.c.v == 1); } } catch (e) { threw++; } }
function accessorRead() { const o = new O(); try { if (o.p !== null) { const one = o.clears; assert(o.p.v == one); } } catch (e) { threw++; } }
function loopRead() {
    const o = new O();
    let turns = 0;
    try {
        if (o.p !== null) {
            for (let i = 0; i < 3; i++) { turns += o.p.v; if (i == 1) change(o); }
        }
    } catch (e) { threw++; }
    assert(turns == 2);
}
function heldRead(i: number) {
    const o = new O();
    try { if (typeof o.q === "string") { const text = "text" + i; change(o); print(text + o.q.length); } } catch (e) { threw++; }
}

// asked again: no error
function asked(): number {
    const o = new O();
    let answers = 0;
    if (o.p !== null && typeof o.q === "string" && o.r !== undefined) {
        change(o);
        if (o.p === null) answers += 1;
        if (!o.p) answers += 2;
        if (typeof o.q === "number") answers += 4;
        if (o.r === undefined) answers += 8;
        answers += o.r ?? 16;
    }
    return answers;
}

// unchanged: read as before
function same(o: O): number {
    let sum = 0;
    if (o.p !== null && typeof o.q === "string" && o.r !== undefined && o.c instanceof D) {
        for (let i = 0; i < 3; i++) { heldText(i); sum += o.p.v + o.q.length + o.r + o.c.v; }
    }
    return sum;
}
let texts = 0;
function heldText(i: number) { const text = "t" + i; texts += text.length; }

function main() {
    nullRead();
    assert(threw == 1);
    unionRead();
    assert(threw == 2);
    optionalRead();
    assert(threw == 3);
    classRead();
    assert(threw == 4);
    accessorRead();
    assert(threw == 5);
    loopRead();
    assert(threw == 6);
    for (let i = 0; i < 20; i++) heldRead(i);
    assert(threw == 26);
    assert(asked() == 31);
    assert(same(new O()) == 12);
    assert(texts == 6);
    print("done.");
}
