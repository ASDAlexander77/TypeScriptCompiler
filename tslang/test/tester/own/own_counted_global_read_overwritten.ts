// Accepted under -mm=own since TSLANG 225 (USER RULING 11-27, TSLANG 219/221): a local holding a global's value, used
// after the global is given another value, takes a reference of its own where own cannot prove the borrow. It was an
// error: "'n' borrows 'G' but is used here after 'G' is released or overwritten" (memory-model fuzzer finding R1).
class N {
    constructor(public x: string) {}
}

function churn() {
    const junk: N[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new N("j" + i));
    }
}

let G = new N("g" + 1);

function reset(i: number) {
    G = new N("r" + i);
}

function again(i: number): string {
    // a `let` holding it, given the global's new value after a call assigned it
    let m = G;
    reset(i);
    m = G;
    churn();
    return m.x;
}

function main() {
    // a `const` holding the value, the global assigned here
    const n = G;
    G = new N("g" + 2);
    churn();
    print(n.x, G.x);

    // a `let` holding it, the global assigned by a call
    let m = G;
    reset(3);
    churn();
    print(m.x, G.x);
    m = G;
    print(m.x);

    // in a loop
    let line = "";
    for (let i = 0; i < 3; i++) {
        const c = G;
        G = new N("l" + i);
        churn();
        line = line + c.x + " ";
    }
    print(line, G.x);

    print(again(5), G.x);

    print("done.");
}
