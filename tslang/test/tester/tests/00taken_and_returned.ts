// An object or a list taken out of a field and returned is the caller's (#2873)
class N {
    next: N | null = null;
    constructor(public v: number) {}
}

type O = { v: number; w: number };

type T = { v: number; l: T | null };

type U = { v: number; l?: U };

class Q {
    h: N | null = null;
    o: O = { v: 0, w: 0 };
    list: number[] = [];
    nodes: N[] = [];
    a: N | null = null;
    b: N | null = null;

    push(v: number) {
        const x = new N(v);
        x.next = this.h;
        this.h = x;
    }

    has(): number {
        return this.h ? 1 : 0;
    }

    take(): N | null {
        const h = this.h;
        this.h = null;
        return h;
    }

    takeLet(): N | null {
        let h = this.h;
        if (!h) return null;
        this.h = null;
        return h;
    }

    takeKnown(): N {
        const h = this.h!;
        this.h = null;
        return h;
    }

    step(): N | null {
        const h = this.h;
        if (!h) return null;
        this.h = h.next;
        h.next = null;
        return h;
    }

    replace(v: number): N | null {
        const h = this.h;
        this.h = new N(v);
        return h;
    }

    // the field keeps it on one way
    takeIf(b: boolean): N | null {
        const h = this.h;
        if (b) this.h = null;
        return h;
    }

    peekOrTake(b: boolean): N | null {
        if (b) return this.h;
        const h = this.h;
        this.h = null;
        return h;
    }

    // read between the two
    counted(): N | null {
        const h = this.h;
        const k = this.has();
        this.h = null;
        if (h) h.v += k;
        return h;
    }

    // left by a throw before the field is emptied
    takeOrThrow(b: boolean): N | null {
        const h = this.h;
        if (b) throw 1;
        this.h = null;
        return h;
    }

    flush(): number[] {
        const l = this.list;
        this.list = [];
        return l;
    }

    flushNodes(): N[] {
        const l = this.nodes;
        this.nodes = [];
        return l;
    }

    swap(o: O): O {
        const p = this.o;
        this.o = o;
        return p;
    }

    shift(): N | null {
        const h = this.a;
        this.a = this.b;
        this.b = null;
        return h;
    }

    through(): N | null {
        return this.take();
    }
}

class R extends Q {
    inherited(): N | null {
        const h = this.h;
        this.h = null;
        return h;
    }
}

function fromOther(q: Q, r: Q): N | null {
    const h = q.h;
    r.h = null;
    return h;
}

function cut(t: T): T | null {
    const l = t.l;
    t.l = null;
    return l;
}

function cutOptional(t: U): U | undefined {
    const l = t.l;
    t.l = undefined;
    return l;
}

function val(n: N | null): number {
    return n ? n.v : -1;
}

function main() {
    for (let i = 0; i < 3; i++) {
        const q = new R();
        assert(q.take() === null && q.takeLet() === null && q.step() === null);
        q.push(1);
        assert(val(q.take()) == 1 && q.h === null);
        q.push(2);
        assert(val(q.takeLet()) == 2 && q.h === null);
        q.push(3);
        assert(q.takeKnown().v == 3 && q.h === null);
        q.push(4);
        q.push(5);
        const s = q.step();
        assert(val(s) == 5 && s!.next === null && val(q.h) == 4);
        assert(val(q.replace(6)) == 4 && val(q.h) == 6);
        const p = q.takeIf(false);
        assert(val(p) == 6 && val(q.h) == 6);
        assert(val(q.takeIf(true)) == 6 && q.h === null && p!.v == 6);
        q.push(7);
        assert(val(q.peekOrTake(true)) == 7 && val(q.h) == 7);
        assert(val(q.peekOrTake(false)) == 7 && q.h === null);
        q.push(8);
        assert(val(q.counted()) == 9 && q.h === null);
        q.push(10);
        let thrown = false;
        try {
            q.takeOrThrow(true);
        } catch (e) {
            thrown = true;
        }

        assert(thrown && val(q.h) == 10);
        assert(val(q.takeOrThrow(false)) == 10 && q.h === null);
        q.push(11);
        assert(val(q.through()) == 11 && val(q.inherited()) == -1);
        q.push(12);
        assert(val(q.inherited()) == 12 && q.h === null);

        q.list.push(1);
        q.list.push(2);
        const l = q.flush();
        assert(l.length == 2 && l[1] == 2 && q.list.length == 0);
        q.nodes.push(new N(13));
        const nodes = q.flushNodes();
        assert(nodes.length == 1 && nodes[0].v == 13 && q.nodes.length == 0);
        const o = q.swap({ v: 1, w: 2 });
        assert(o.v == 0 && q.o.w == 2);
        q.a = new N(14);
        q.b = new N(15);
        assert(val(q.shift()) == 14 && val(q.shift()) == 15 && q.shift() === null);

        const r = new Q();
        q.push(16);
        assert(val(fromOther(q, r)) == 16 && val(q.h) == 16);
        assert(val(fromOther(q, q)) == 16 && q.h === null);

        const t: T = { v: 1, l: { v: 2, l: null } };
        assert(cut(t)!.v == 2 && t.l === null && cut(t) === null);
        const u: U = { v: 1, l: { v: 2 } };
        assert(cutOptional(u)!.v == 2 && u.l === undefined && cutOptional(u) === undefined);
    }

    print("done.");
}
