// TSLANG 240, found by the memory-model fuzzer (mm_fuzz.py --classes): a value no name holds, lent by a call or read
// out of a field, given straight to a method that frees where it came from. Under -mm=own `k.add2(k.first())` was
// refused while `const f = k.first(); k.add2(f)` was counted; now each takes a count of its own across the call.
// And the receiver lent back by a call (`k.self()`, `k.add2(...)` returning `this`) is `k`: what the call frees through
// it is `k`'s - own took it for an object of its own and freed `k.arr` under the borrow (a crash). Every model runs it;
// the callees allocate after the free, so a block freed early shows as a wrong value.

class W {
    x: number;
    constructor(x: number) {
        this.x = x;
    }
}

class V {
    x: number;
    w: W;
    constructor(x: number) {
        this.x = x;
        this.w = new W(x);
    }
}

class N {
    v: V;
    items: V[];
    constructor(v: V) {
        this.items = [new V(v.x)];
        this.v = v;
    }
}

function mk(i: number): N {
    return new N(new V(i));
}

function churn() {
    const hold: N[] = [];
    for (let i = 0; i < 64; i++) {
        hold.push(new N(new V(777)));
    }
}

class K {
    n: N = mk(1);
    arr: N[] = [mk(2), mk(3)];
    tag: number = 0;

    first(): N {
        return this.arr[0];
    }

    head(): N {
        return this.n;
    }

    self(): this {
        return this;
    }

    add2(x: N): this {
        this.arr = [mk(9), mk(9)];
        this.n = mk(8);
        churn();
        this.tag += x.v.x + x.items[0].x;
        return this;
    }

    run2(x: N): number {
        this.arr.length = 0;
        this.arr.push(mk(5));
        churn();
        return x.v.w.x;
    }
}

function main() {
    let s: number = 0;
    const k = new K();
    const k2 = new K();
    for (let i = 0; i < 3; i++) {
        k.add2(k.first());
        k.add2(k.head());
        s += k.run2(k.first());
        s += k.run2(k.arr[0]);
        k.self().add2(k.arr[0]);
        k.self().add2(k.first());
        k.add2(k.head()).add2(k.first());
        k.add2(k.head()).self().add2(k.first());
        s += k.self().run2(k.first());
        const q = k.self();
        q.add2(k.first());
        k2.self().add2(k.first());
        if (i > 0) {
            k.add2(k.first());
        } else {
            s += k.run2(k.head());
        }
        k.arr.push(mk(i));
    }

    churn();
    print(s, k.tag, k2.tag, k.arr.length);
    assert(s == 77 && k.tag == 434 && k2.tag == 54 && k.arr.length == 3);
    print("done.");
}
