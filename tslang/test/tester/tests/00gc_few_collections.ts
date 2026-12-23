// The collector runs once in some megabytes of new memory, not once in a few hundred kilobytes: a program with a small
// heap that makes many short-lived objects spent most of its time collecting it.

declare function GC_get_gc_no(): index;

class Node2 {
    constructor(public left: number, public right: number, public next: Node2 | null) {
    }
}

function make(count: int): number {
    let sum: number = 0;
    let last: Node2 | null = null;
    for (let i = 0; i < count; i++) {
        last = new Node2(i, i + 1, i % 100 == 0 ? null : last);
        sum += last.left;
    }

    return sum;
}

function main() {
    const before = GC_get_gc_no();
    // some 32 MB
    assert(make(1000000) == 499999500000, "sum");
    const collections: int = GC_get_gc_no() - before;
    if (collections > 20) {
        print("collections:", collections);
    }

    assert(collections <= 20, "too many collections");
    print("done.");
}
