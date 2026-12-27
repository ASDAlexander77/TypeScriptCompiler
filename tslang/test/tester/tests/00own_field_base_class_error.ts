// #2582's limit: a field of a base class is one place, whichever class it is reached through. A callee that overwrites
// it through the base ends a borrow read through the derived class: still refused.
class Dev {
    constructor(public handle: int) {}
}

class Base { part: Dev | null = new Dev(5); }
class Derived extends Base { extra = 1; }

function resetBase(b: Base) { b.part = new Dev(50); }

function viaBase(d: Derived, b: Base): int {
    const mine = d.part!;
    resetBase(b);
    return mine.handle;
}

function main() {
    const d = new Derived();
    print(viaBase(d, d));
}
