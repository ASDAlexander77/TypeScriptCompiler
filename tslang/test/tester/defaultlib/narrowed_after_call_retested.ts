// A place a test narrowed, asked about again after a call that gave it another value (#2678): the test sees the value it
// has now. Compared with Node.
class D { v = 1; name() { return "D" + this.v; } }
class E { w = 2; }
type Shape = { kind: "a", a: string } | { kind: "b", b: number };
class O {
    p: D | null = new D();
    q: number | string = "s";
    r?: number = 1;
    n: string | null = "text";
    s: Shape = { kind: "a", a: "x" };
    any: any = "any";
    c: D | E | string = new D();
    get clears(): number { this.p = null; return 1; }
}
function change(o: O) { o.p = null; o.q = 7; o.r = undefined; o.n = null; o.s = { kind: "b", b: 5 }; o.any = 6; o.c = new E(); }
function show(v: number | string) { console.log("show", v); }
function isMissing(d: D | null) { return d === null; }

function comparisons(o: O) {
    if (o.p !== null && typeof o.q === "string" && o.r !== undefined && o.n) {
        change(o);
        console.log(o.p === null, o.p == null, o.p !== null, null === o.p);
        console.log(typeof o.q, typeof o.q === "number", o.q === 7);
        console.log(o.r === undefined, o.n === null);
        if (!o.p) console.log("no p");
        if (o.n) console.log("wrong"); else console.log("no n");
        console.log(o.n ? "wrong" : "none", o.n ?? "default");
        console.log(o.p?.v, o.p?.name(), o.r ?? 11);
        show(o.q);
        const q: number | string = o.q;
        console.log(q, isMissing(o.p));
    }
}
function shapes(o: O) {
    if (o.s.kind === "a") {
        console.log(o.s.a);
        change(o);
        console.log(o.s.kind === "a", o.s.kind);
        switch (o.s.kind) {
            case "a": console.log("wrong"); break;
            case "b": console.log("b now"); break;
        }
    }
}
function classes(o: O) {
    if (o.c instanceof D) {
        console.log(o.c.v);
        change(o);
        console.log(o.c instanceof D, o.c instanceof E);
    }
}
function returns(o: O): string {
    if (o.p !== null) {
        change(o);
        if (o.p === null) return "null now";
        return o.p.name();
    }
    return "none";
}
function loops(o: O): number {
    let sum = 0;
    if (o.p !== null) {
        for (let i = 0; i < 3; i++) {
            if (o.p === null) { sum += 100; o.p = new D(); }
            sum += o.p.v;
            if (i == 1) change(o);
        }
    }
    return sum;
}
function accessors(o: O): string {
    if (o.p !== null) {
        const one = o.clears;
        return o.p === null ? "cleared" + one : "wrong";
    }
    return "none";
}
function unchanged(o: O): string {
    let text = "";
    if (o.p !== null && typeof o.q === "string" && o.c instanceof D && typeof o.any === "string" && o.r !== undefined) {
        for (let i = 0; i < 2; i++) {
            console.log("turn", i);
            text += o.p.name() + o.q.length + o.c.v + o.any.length + (o.r + 1);
        }
    }
    return text;
}
class Node1 { id: number; next: Node1 | null; constructor(id: number, next: Node1 | null) { this.id = id; this.next = next; } }
function list(head: Node1): string {
    let text = "";
    let at = head;
    while (at.next !== null) {
        console.log("at", at.id);
        text += at.next.id;
        at = at.next;
    }
    return text;
}
function locals(): string {
    let d: D | null = new D();
    const clear = () => { d = null; };
    if (d !== null) {
        clear();
        if (d === null) return "local null";
        return "wrong";
    }
    return "none";
}
async function waits(o: O): Promise<string> {
    if (o.p !== null) {
        await null;
        change(o);
        await null;
        if (!o.p) return "gone";
        return o.p.name();
    }
    return "none";
}

comparisons(new O());
shapes(new O());
classes(new O());
console.log(returns(new O()));
console.log(loops(new O()));
console.log(accessors(new O()));
console.log(unchanged(new O()));
console.log(list(new Node1(1, new Node1(2, new Node1(3, null)))));
console.log(locals());
waits(new O()).then(text => { console.log(text); console.log("done."); });
