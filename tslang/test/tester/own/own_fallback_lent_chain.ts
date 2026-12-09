// -mm=own --own-fallback=count: an element of an array kept through two calls that each hand back what they are
// given (`ys.push(id(id(xs[0])))`). Each call's result arrives, in rc's IR, owning the count rc's `id` took for its
// return, which own's `id` never takes: counted with rc's ops alone, the inner result was freed while the array held
// it, and this stayed an error. The count is now taken right after each call (holdRefusedBorrows), and the element
// goes into the array with a count for the array. Refused without the flag.
class Node {
    constructor(public v: string) {}
}

function id(n: Node) {
    return n;
}

function main() {
    const ys: Node[] = [];
    for (let i = 0; i < 3; i++) {
        const xs = [new Node("a" + i)];
        ys.push(id(id(xs[0])));
    }

    print(ys.length);
    print("done.");
}
