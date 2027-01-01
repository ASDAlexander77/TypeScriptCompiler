// Refused before #2978: what a call hands back of what it was given is now counted where neither a move nor a borrow is
// proven (own warns), and the output is what gc prints. What it was written for:
// -mm=own --own-fallback=count: an element of an array given to a function that hands it back (`id(o) {
// return o; }`) and pushed or unshifted into another array. Own refuses the second owner, as it refuses
// `ys.push(xs[0])`; with the flag the element is counted, as it is kept straight: the array it is pushed
// into takes a count of its own, made right after the call (the call's result carries none - rc's
// retain is taken inside `id`, which own erases because `id` lends). The objects outlive the arrays they
// were read out of.
class Node {
    constructor(public v: string) {}
}

function id(n: Node) {
    return n;
}

function churn() {
    const junk: Node[] = [];
    for (let i = 0; i < 8; i++) {
        junk.push(new Node("j" + i));
    }
}

function main() {
    const ys: Node[] = [];
    for (let i = 0; i < 3; i++) {
        const xs = [new Node("a" + i), new Node("b" + i)];
        ys.push(id(xs[0]));
        ys.unshift(id(xs[1]));
        churn();
    }

    churn();
    let s = "";
    for (const y of ys) {
        s += y.v + ",";
    }

    print(s);
    assert(s == "b2,b1,b0,a0,a1,a2,");
    print("done.");
}
