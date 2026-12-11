// -mm=own accepts (spec 36, since object-literal references #1205 - USER RULING 2026-12-11): `mk` moves `n` into the
// object it returns, so `r` owns both records it holds - the first with the Node it took, the second with a new one -
// and replacing the first frees it, with its Node, once. (It was refused as a tuple that borrows `n` meeting one that
// owns a block: own_err_value_record_mixed_local.)
class Node {
    v = 0;

    constructor(v: number) {
        this.v = v;
    }
}

type Rec = { s: Node; k: number };

function mk(n: Node): Rec {
    return { s: n, k: 1 };
}

function main() {
    const n = new Node(5);
    let r = mk(n);
    assert(r.s.v == 5 && r.k == 1, "the first record");
    r = { s: new Node(7), k: 2 };
    assert(r.s.v == 7 && r.k == 2, "the second record");
    print("done.");
}
