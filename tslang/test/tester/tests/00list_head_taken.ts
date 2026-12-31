// The head of a list taken off it: the object, its `next` moved to the list's place and emptied (#2872)
class N {
    next: N | null = null;
    constructor(public v: number) {}
}

class List {
    h: N | null = null;
    n = 0;

    push(v: number) {
        const x = new N(v);
        x.next = this.h;
        this.h = x;
        this.n++;
    }

    pop(): N | null {
        const h = this.h;
        if (!h) return null;
        this.h = h.next;
        h.next = null;
        this.n--;
        return h;
    }

    popInArm(): N | null {
        const h = this.h;
        if (h) {
            this.h = h.next;
            h.next = null;
            this.n--;
        }

        return h;
    }

    popRest(): N | null {
        const h = this.h;
        if (!h) return null;
        const rest = h.next;
        h.next = null;
        this.h = rest;
        this.n--;
        return h;
    }

    // the value only
    popValue(): number {
        const h = this.h;
        if (!h) return -1;
        this.h = h.next;
        this.n--;
        return h.v;
    }
}

// what follows a node, handed over
function cut(n: N): N | null {
    const rest = n.next;
    n.next = null;
    return rest;
}

class Holder {
    kept: N | null = null;

    keepRest(n: N) {
        const rest = n.next;
        n.next = null;
        this.kept = rest;
    }
}

function filled(count: number): List {
    const l = new List();
    for (let i = 0; i < count; i++) l.push(i);
    return l;
}

function main() {
    for (let round = 0; round < 3; round++) {
        const l = filled(9);
        const a = l.pop();
        const b = l.popInArm();
        const c = l.popRest();
        assert(a !== null && a.v == 8 && a.next === null);
        assert(b !== null && b.v == 7 && b.next === null);
        assert(c !== null && c.v == 6 && c.next === null);
        assert(l.popValue() == 5);
        assert(l.n == 5 && l.h!.v == 4 && l.h!.next!.v == 3);
        while (l.pop()) {}
        assert(l.h === null && l.n == 0);
        assert(l.pop() === null && l.popInArm() === null && l.popRest() === null && l.popValue() == -1);
    }

    const l = filled(4);
    const rest = cut(l.h!);
    assert(l.h!.next === null && rest!.v == 2 && rest!.next!.v == 1);

    const m = filled(3);
    const holder = new Holder();
    holder.keepRest(m.h!);
    assert(m.h!.next === null && holder.kept!.v == 1 && holder.kept!.next!.v == 0);
    print("done.");
}
