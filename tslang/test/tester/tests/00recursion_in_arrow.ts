// #1576: a function that calls itself as the value of an arrow in its body
interface Tree { v: number; kids: Tree[] }

function each(a: Tree[], f: (t: Tree) => void) {
    for (const t of a) f(t);
}

let seen = "";

function walk(t: Tree) {
    seen += t.v;
    each(t.kids, k => walk(k));
}

function down(n: number) {
    const next = () => down(n - 1);
    if (n > 0) next();
    else seen += "end";
}

class Node {
    kids: Node[] = [];
    constructor(public v: number) { }

    visit(f: (n: number) => void) {
        const go = (k: Node) => k.visit(f);
        f(this.v);
        for (const k of this.kids) go(k);
    }

    depth(n: number): number {
        const next = () => this.depth(n - 1);
        return n > 0 ? next() + 1 : 0;
    }

    static count(n: number) {
        const next = () => Node.count(n - 1);
        seen += n;
        if (n > 0) next();
    }
}

class Loud extends Node {
    calls = 0;
    depth(n: number): number {
        this.calls++;
        return super.depth(n) + 10;
    }
}

function main() {
    walk({ v: 1, kids: [{ v: 2, kids: [] }, { v: 3, kids: [{ v: 4, kids: [] }] }] });
    assert(seen == "1234", "a function");
    seen = "";
    down(3);
    assert(seen == "end", "a local arrow");
    const root = new Node(1);
    root.kids.push(new Node(2));
    let sum: number = 0;
    root.visit(n => { sum += n; });
    assert(sum == 3 && root.depth(4) == 4, "methods");
    seen = "";
    Node.count(2);
    assert(seen == "210", "a static one");
    const loud = new Loud(1);
    assert(loud.depth(2) == 32 && loud.calls == 3, "the override is the one called");
    assert([4, 5].pop() == 5 && [1, 2].shift() == 1 && [1, 2].push(3) == 3, "a literal's pop, shift and push");
    print("done.");
}
