// Accepted under -mm=own since TSLANG 225 (USER RULING 11-27, TSLANG 219/221): the local takes a reference of its
// own where own cannot prove the borrow. It was refused because `c` names the read of `K.w` itself, a borrow of the block the static owns. The
// top-level loop gives `K.w` a new value before `c` is read, which frees that block.
class V {
    a: number[] = [];
    constructor(public x: number) {
        for (let i = 0; i < 64; i++) {
            this.a.push(i);
        }
    }
}

class K {
    static w: V;
}

for (let i = 0; i < 5; i++) {
    const c = K.w;
    K.w = new V(i + 1);
    const z = new V(999);
    if (i > 0) {
        print(c.x, c.a.length);
    }
    z.x = 1000 + i;
}

function main() {
    print(K.w.x);
    print("done.");
}
