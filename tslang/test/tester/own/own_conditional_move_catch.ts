// @strict-null false
// `v` moves into `best` on one path only inside a catch clause: it is emptied where it is moved, and its release
// stays for the path that did not move it (#2862; refused before).
class V {
    constructor(public x: number) {}
}

function mkt(n: number) {
    if (n > 5) {
        throw n;
    }

    return new V(n);
}

function test(c: boolean) {
    let best: V = undefined;
    let v = mkt(1);
    try {
        mkt(9);
    } catch {
        if (c) {
            best = v;
        }
    }

    print(best != undefined);
}

function main() {
    test(true);
    test(false);
    print("done.");
}
