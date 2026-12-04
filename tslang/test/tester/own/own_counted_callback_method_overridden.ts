// TSLANG 240: once refused; the value given to the call that may free it, whatever form the argument has, now takes
// a reference of its own across the call (USER RULINGS 11-27 and 12-04), and the output matches -mm=rc.
// -mm=own used to reject: `forEach` lends an element to its callback, and a call through Bag's vtable may
// reach Bag2's override, so the callbacks Bag's callers pass are not all the method may call through
// `f` - nothing says it frees nothing. (Without the override, the callbacks' facts are its.)
class Node {
    constructor(public n: number) {}
}

class Bag {
    items: Node[] = [];

    forEach(f: (s: Node) => void) {
        for (let i = 0; i < this.items.length; i++) f(this.items[i]);
    }
}

class Bag2 extends Bag {
    forEach(f: (s: Node) => void) {
        this.items = [];
    }
}

function main() {
    const b: Bag = new Bag2();
    b.items.push(new Node(3));
    b.forEach((s) => print(s.n));
}
