// Accepted under -mm=own since TSLANG 224 (USER RULING 11-28): a local declared without a value starts empty, as under
// rc, and owns what it is given; where own cannot prove the move or the borrow, it is counted. It was an error: "'d'
// owns nothing under -mm=own (it is declared without a value ...), so it cannot be given a new value here".
// (One declared in a catch or finally clause still owns nothing: own_err_catch_let_without_value.)
class C {
    constructor(public s: string) {}
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new C("j" + i));
    }
}

function main() {
    let d: C;
    d = new C("d" + 1);
    print(d.s);

    // given a value another local keeps
    const t = new C("t" + 2);
    let x: C;
    x = t;
    churn();
    print(x.s, t.s);

    // given a value on each branch, then a new one
    let y: C;
    if (t.s.length > 1) y = t; else y = new C("e" + 3);
    churn();
    print(y.s);
    y = new C("y" + 4);
    churn();
    print(y.s, t.s);

    // given an element of an array, which keeps it
    const arr = [new C("a" + 5), new C("a" + 6)];
    let z: C;
    z = arr[1];
    churn();
    print(z.s, arr.length);
}
