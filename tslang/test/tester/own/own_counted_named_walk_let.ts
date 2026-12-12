// -mm=own: the head is given up while `node` still borrows the list (the walk itself, 00for_optional_class_condition
// in the corpus, compiles): `node` is counted, with a warning that names it, and prints 3 as gc does. Was
// own_err_named_walk_let: refused, pinning that the error named `node` without --di (#1292).
class Node {
    constructor(public value: number, public next: Node | undefined) {}
}

function main() {
    let head: Node | undefined = new Node(1, new Node(2, undefined));
    let sum: number = 0;
    for (let node = head; node; node = node.next) {
        sum += node.value;
        head = undefined;
    }

    print(sum);
}
