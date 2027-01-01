// Refused before #2978: what a call hands back of what it was given is now counted where neither a move nor a borrow is
// proven (own warns), and the output is what gc prints. What it was written for:
// -mm=own, phase 4 rejects: `b` is declared from a method's borrowed result, then the owner of
// the field it borrows is assigned.
class C {
    constructor(public x: number) {}
}

class H {
    c: C = new C(0);
    first() {
        return this.c;
    }
}

function main() {
    let h = new H();
    let b = h.first();
    h = new H();
    print(b.x);
}
