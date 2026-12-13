// -mm=own --own-fallback=count: a value moved into a tuple literal nested in a tuple local's literal (`[x, [x, a]]`) or
// in an object literal's field, and used again after it, is counted as rc counts it: the inner tuple's operand gets a
// count of its own where the tuple is made, as an object literal's field does where it is stored. Each value is read
// after churn() has reused anything freed too early.
class C {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new C(999));
    }
}

// an array `let`, two levels down
function nested(x: number): number {
    let a = [x, x];
    const nt: [number, [number, number[]]] = [x, [x, a]];
    a.push(1);
    churn();
    return nt[1][1].length + a.length;
}

// a class object, three levels down
function deeper(x: number): number {
    const c = new C(x);
    const nt: [number, [number, [number, C]]] = [x, [x, [x, c]]];
    churn();
    return nt[1][1][1].v[0] + c.x;
}

// a tuple in an object literal's field
function inRecord(x: number): number {
    let a = [x];
    const r = { t: [x, a] as [number, number[]], n: x };
    a.push(2);
    churn();
    return r.t[1].length + a.length;
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += nested(i) + deeper(i) + inRecord(i);
    }

    print(total);
}
