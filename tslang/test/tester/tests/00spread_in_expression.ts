// a generator or an iterable spread inside &&, || and ?: in a function (#1686), and a class that implements Iterable<T> by
// its [Symbol.iterator] (#1682)
interface Iterable<T> {
    next: () => { value: T, done: boolean };
}

class Words implements Iterable<string> {
    constructor(private count: number) {
    }

    *[Symbol.iterator]() {
        for (let i = 0; i < this.count; i++) yield "word" + i;
    }
}

function* numbers(n: number) {
    for (let i = 0; i < n; i++) yield i;
}

function count(items: string[]): number {
    return items.length;
}

function main() {
    let yes = true;
    let no = false;
    assert(yes && [...numbers(2)].length == 2);
    assert(!(no && [...numbers(2)].length == 2));
    assert(no || [...numbers(3), 7].length == 4);
    const n = yes ? [...numbers(2)].length : 0;
    assert(n == 2);

    for (let i = 0; i < 3; i++) {
        assert(yes && count([...new Words(i)]) == i && [...new Words(2), "x" + i][2] == "x" + i);
    }

    print("done.");
}

main();
