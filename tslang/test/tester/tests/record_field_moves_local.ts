// a list built from its head with an object literal, `h = { v: i, next: h }`: the record takes h's value, which h is
// given the record for at once (-mm=own: it borrowed h, then h was assigned, 20806, #2072)
interface Node2 { v: number; next?: Node2 }
type N = { v: number; next?: N };

function sum(n: number) {
    let h: Node2 | undefined;
    for (let i = n; i > 0; i--) h = { v: i, next: h };
    let c = h;
    let s = 0;
    while (c) {
        s += c.v;
        c = c.next;
    }

    return s;
}

function main() {
    assert(sum(3) == 6, "interface list");
    assert(sum(100) == 5050, "a longer one");

    let t: N | undefined;
    t = { v: 1, next: t };
    t = { v: 2, next: t };
    assert(t.v == 2 && t.next?.v == 1 && !t.next?.next, "object type list");

    print("done.");
}
