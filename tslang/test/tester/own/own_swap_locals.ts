// -mm=own (#1455, USER RULING): `[a, b] = [b, a]` of two locals is an exchange, two loads and two stores (ts.Swap), as
// of two elements or fields: nothing is counted or released. It was refused ("'a' borrows an element and cannot be
// stored, returned or captured"): the array literal took a borrow of each local's value. Of class objects, arrays,
// parameters (which still go through the array literal), numbers and strings; in a loop that makes a new array each
// round, where a leak or a double free shows.
class C {
    v: number;
    constructor(v: number) {
        this.v = v;
    }
}

function params(p: C, q: C): number {
    [p, q] = [q, p];
    return p.v * 10 + q.v;
}

function main() {
    let n1 = 1;
    let n2 = 2;
    [n1, n2] = [n2, n1];
    let s1 = "a";
    let s2 = "b";
    [s1, s2] = [s2, s1];
    let x = new C(1);
    let y = new C(2);
    [x, y] = [y, x];
    print(n1, n2, s1, s2, x.v, y.v, params(new C(3), new C(4)));

    let total: number = 0;
    let a: number[] = [1];
    let b: number[] = [2];
    for (let i = 0; i < 100000; i++) {
        [a, b] = [b, a];
        a = [i];
        total += a[0] + b[0];
    }
    print(total);
    print("done.");
}
