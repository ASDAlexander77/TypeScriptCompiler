// -mm=own rejects: a local declared without a value in a catch clause owns nothing (MLIRGen makes no owner there, whose
// release would be a call inside an exception funclet), so a new value stored into it later has no owner to release it.
// (One declared anywhere else starts empty and owns what it is given: own_counted_let_without_value.)
class C {
    constructor(public x: number) {}
}

function main() {
    try {
        throw new C(1);
    } catch (e) {
        let d: C;
        d = new C(2);
        print(d.x);
    }
}
