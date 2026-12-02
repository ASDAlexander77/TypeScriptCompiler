// -mm=own --own-fallback=count still rejects: an element of an array kept through two calls that each
// hand back what they are given (`ys.push(id(id(xs[0])))`). Counted, the element keeps rc's ops, and
// rc's release of the inner call's result - the reference rc's `id` retains for its return - gives back
// one own's `id` never gave: the element was freed while the array it was pushed into held it. One call
// (own_fallback_lent_pushed) is counted.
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
