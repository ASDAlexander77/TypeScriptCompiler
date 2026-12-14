// An arrow in a class's generator method uses `this`: it is the method's object (lexical `this`), not the
// generator's state object that next() runs on (#1365: "Can't resolve property 's' of type {.step:number}")
class S {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

class H {
    s: S = new S(3);
    k: number = 10;

    *gen(arr: S[]) {
        for (const q of arr) {
            const g = () => this.s.v[0];
            yield g() + q.x;
        }
    }

    // an arrow nested in an arrow, and `this` used directly beside it
    *gen2() {
        const outer = () => {
            const inner = () => this.k;
            return inner() + this.s.x;
        };
        yield outer();
        yield this.k;
    }

    // a function expression keeps its own `this`
    *gen3() {
        const f = function (this: H) {
            return this.k;
        };
        yield f(this);
    }
}

function main() {
    const h = new H();
    let total: number = 0;
    for (const n of h.gen([new S(1), new S(2)])) total += n;
    print(total);
    assert(total == 9, "arrow this");

    let total2: number = 0;
    for (const n of h.gen2()) total2 += n;
    print(total2);
    assert(total2 == 23, "nested arrow this");

    print("done.");
}
