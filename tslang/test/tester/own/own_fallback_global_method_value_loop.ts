// -mm=own --own-fallback=count: globals bound by their initializers to method values - of a temporary (`mv(3).get`, the
// global owns it) and of a global's field (`G.v.get`, counted: the method value carries the object's tag, so the
// global's count is an extra owner of the object) - then given new method values and the field a new object, round
// after round. Each call follows churn(), so anything freed too early is reused; a leak shows as growth.
class V {
    v: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 50; k++) {
            this.v.push(k);
        }
    }

    get(): number {
        return this.x + this.v[1];
    }
}

class N {
    v = new V(4);
}

function mv(x: number) {
    return new V(x);
}

function churn() {
    const junk: V[] = [];
    for (let i = 0; i < 8; i++) {
        junk.push(new V(777));
    }
}

let G = new N();
let fromTemporary: () => number = mv(3).get;
let fromField: () => number = G.v.get;

function main() {
    let total = 0;
    churn();
    total += fromTemporary() + fromField();
    for (let i = 0; i < 100000; i++) {
        G.v = mv(i);
        churn();
        total += fromField();
        fromField = G.v.get;
        fromTemporary = mv(i + 1).get;
        churn();
        total += fromTemporary() + fromField();
    }

    print(total);
}
