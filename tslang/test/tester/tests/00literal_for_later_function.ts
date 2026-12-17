// An object literal with a function of untyped parameters, given to a function declared further down (#1723)

interface Ops {
    add: (a: number) => number;
}

function arrow() {
    return viaInterface({ add: a => a * 2 });
}

function method() {
    return viaInterface({ add(a) { return a * 3; } });
}

function typeLiteral() {
    return viaType({ add: a => a * 4 });
}

class Holder {
    static one() {
        return viaInterface({ add: a => a * 5 });
    }

    two() {
        return viaInterface({ add: a => a * 6 });
    }
}

function viaInterface(o: Ops) {
    return o.add(4);
}

function viaType(o: { add: (a: number) => number }) {
    return o.add(4);
}

assert(arrow() == 8, "an arrow");
assert(method() == 12, "a method");
assert(typeLiteral() == 16, "an object type");
assert(Holder.one() == 20, "in a static method");
assert(new Holder().two() == 24, "in a method");
print("done.");
