// -mm=own: a global bound by its initializer to a temporary object's method (`let fromTemporary = mv(3).get`): the method
// value takes the temporary in (a method value stored moves its object - USER RULING 2026-11-16), so the global owns
// it. The temporary was freed at the end of the initializer, and the global's method ran on freed memory.
class V {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }

    get(): number {
        return this.x + this.v[0];
    }
}

function mv(x: number) {
    return new V(x);
}

function churn() {
    const junk: V[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new V(777));
    }
}

let fromTemporary: () => number = mv(3).get;
const fromNew: () => number = new V(4).get;

function main() {
    let total = 0;
    for (let i = 0; i < 1000; i++) {
        churn();
        total += fromTemporary() + fromNew();
    }

    print(total);
}
