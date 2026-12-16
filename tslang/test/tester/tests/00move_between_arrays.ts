// an element taken out of one array and put into another moves, -mm=own too (pop and shift are T | undefined, #1545)
class K { constructor(public v: number) { } }

class Queue<T> {
    items: T[] = [];
    out: T[] = [];
    put(...items: T[]) {
        for (let i = 0; items.length > 0; i++) this.items.splice(i, 0, items.shift());
    }
    turn() { while (this.items.length > 0) this.out.push(this.items.pop()); }
    back() { while (this.out.length > 0) this.items.unshift(this.out.shift()); }
}

function main() {
    const q = new Queue<K>();
    q.put(new K(1), new K(2), new K(3));
    q.turn();
    assert(q.out.length == 3 && q.out[0].v == 3 && q.out[2].v == 1, "objects");
    q.back();
    assert(q.out.length == 0 && q.items.length == 3 && q.items[0].v == 1 && q.items[2].v == 3, "and back");

    const s = new Queue<string>();
    s.put("a" + 1, "b" + 2);
    s.turn();
    assert(s.out.length == 2 && s.out[0] == "b2" && s.out[1] == "a1", "strings");

    const n = new Queue<number>();
    n.put(1.5, 2.5);
    n.turn();
    assert(n.out[0] == 2.5 && n.out.pop() == 1.5 && n.out.length == 1, "numbers");
    print("done.");
}
