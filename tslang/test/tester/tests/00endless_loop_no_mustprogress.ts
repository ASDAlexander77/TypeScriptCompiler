// An endless loop with no side effects runs forever, as in JavaScript, which has no forward-progress rule
// (#1484). Functions were `mustprogress`, under which LLVM took such a loop for one that ends - undefined
// behaviour, compiled to a trap that stopped the program at once. Checked on the IR (no `mustprogress`), as a
// run would not end; the loops are exported, kept, and never called.

export function spin() {
    let c = 0;
    while (true) {
        c++;
    }
}

export function spinStep() {
    let c = 0;
    for (let k = 0; k < 2; k += 0) {
        c++;
    }
}

function main() {
    print("done.");
}
