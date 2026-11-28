// Accepted under -mm=own since TSLANG 225 (USER RULING 11-27, TSLANG 219/221): the local takes a reference of its
// own where own cannot prove the borrow. It was refused because `c` borrows what `G` holds, and `step` calls `reset`, which gives `G` a new value
// and frees that object while `c` still reads it.
class V {
    constructor(public x: number) {}
}

let G = new V(0);

function reset() {
    G = new V(1);
}

function step() {
    reset();
}

function main() {
    const c = G;
    step();
    print(c.x);
}
