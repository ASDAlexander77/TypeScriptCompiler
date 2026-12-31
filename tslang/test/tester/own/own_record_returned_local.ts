// -mm=own: the returned literal takes what the `let` `d` owns (#2871). It was refused.
class V {
    constructor(public x: number) {}
}

function churn() {
    const keep: V[] = [];
    for (let i = 0; i < 200; i++) {
        keep.push(new V(77777));
    }
    return keep.length;
}

interface Ray { start: V; dir: V; }

function mk(): Ray {
    let d = new V(1);
    return { start: d, dir: new V(2) };
}

function main() {
    const r = mk();
    churn();
    assert(r.start.x == 1 && r.dir.x == 2);
    print("done.");
}
