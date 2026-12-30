// A generic function given an array of integers and a function of numbers: T is what the array holds (#2802); `typeof` of an `any`
// told as a function (#2801); a class with an index signature read through an `any` (#2794); a rest element of an assignment (#2803)
function sortBy<T>(items: T[], compare: (a: T, b: T) => number): T[] {
    for (let i = 0; i < items.length; i++) {
        for (let j = 0; j + 1 < items.length - i; j++) {
            if (compare(items[j], items[j + 1]) > 0) {
                const held = items[j];
                items[j] = items[j + 1];
                items[j + 1] = held;
            }
        }
    }

    return items;
}

function best<T>(items: T[], score: (item: T) => number): T {
    let found = items[0];
    for (const item of items) if (score(item) > score(found)) found = item;
    return found;
}

function text(v: any): string {
    if (typeof v === "function") return "function";
    return typeof v;
}

class Letters {
    held = ["a", "b"];
    get length(): number { return 2; }
    [index: number]: string;
    get(index: number): string { return this.held[index]; }
}

function main() {
    const xs = [3, 1, 2];
    sortBy(xs, (a: number, b: number) => a - b);
    assert(xs[0] == 1 && xs[1] == 2 && xs[2] == 3, "sorted in place");
    assert(best(xs, (x: number) => x / 2) == 3, "best");
    assert(best(xs, (x: number) => -x) == 1, "best of negated");

    assert(text(() => 1) == "function" && text(1) != "function" && text("s") == "string", "typeof");

    let first: number = 0;
    let rest: number[] = [];
    const from: number[] = [1, 2, 3];
    [first, ...rest] = from;
    assert(first == 1 && rest.length == 2 && rest[0] == 2 && rest[1] == 3, "rest");

    if (__MEMORY_MODEL__ != "own") {
        const letters: any = new Letters();
        assert(letters[1] == "b" && letters.length == 2, "index signature");
    }

    print("done.");
}
