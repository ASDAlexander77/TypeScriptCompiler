// Arrows in an object literal in a static method, and in a static field's (#1717, #1721); `++` of a missing number (#1722)

interface Ops {
    add: (a: number) => number;
}

class Holder {
    static step = 5;
    static ops: { add: (a: number) => number };
    static written: { add: (a: number) => number } = { add: a => a + 3 };

    static init() {
        this.ops = { add: a => a + 1 };
    }

    static local() {
        const o = { p: (a: number) => a + this.step, q: function (a: number) { return a; } };
        return o.p(2) + o.q(1);
    }

    static given() {
        return apply({ add: a => a * 2 });
    }
}

function apply(ops: Ops) {
    return ops.add(4);
}

Holder.init();
assert(Holder.ops.add(2) == 3, "assigned in a static method");
assert(Holder.written.add(2) == 5, "a static field's");
assert(Holder.local() == 8, "a local, this is the class");
assert(Holder.given() == 8, "an argument");

const o: { n?: number } = {};
o.n!++;
assert(o.n! != o.n!, "a missing number");
o.n = 1;
assert(o.n!++ == 1 && ++o.n! == 3 && +o.n! == 3, "a number");
print("done.");
