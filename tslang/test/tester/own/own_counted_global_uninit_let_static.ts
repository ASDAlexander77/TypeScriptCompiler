// Accepted under -mm=own since TSLANG 224 (USER RULING 11-28): a `let l!: V` declared without a value owns what it is
// given, so `l = c` of a read of the static field 'K.w' takes a reference of its own (rc's retain before the store, kept), and
// the rounds after read it after the overwrite freed the old value's other owner. It was an error: the slot owned
// nothing, so it only borrowed the static field 'K.w', which the overwrite freed. (The `let` was in the loop then, read in a round
// that gave it no value: under rc that reads null.)
class V {
    a: number[] = [];
    constructor(public x: number) {
        for (let i = 0; i < 64; i++) {
            this.a.push(i);
        }
    }
}

@noinline
function churn() {
    const junk: V[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new V(999));
    }
}

class K {
    static w: V;
    static {
        let l!: V;
        for (let i = 0; i < 4; i++) {
            if (i > 1) {
                print(l.x, l.a.length);
            }
            const c = K.w;
            if (i == 1) {
                l = c;
            }
            K.w = new V(i + 1);
            churn();
        }
    }
}

function main() {
    print(K.w.x);
    print("done.");
}
