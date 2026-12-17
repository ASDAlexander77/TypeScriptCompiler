// The entries and values of an object with optional fields (#1696), an array of tuples spread in a typed literal (#1697)
// and a const of a shifted element read after it was pushed (#1698)

function joined(texts: string[]) {
    let result = "";
    for (const text of texts) result += text + ";";
    return result;
}

function testEntries() {
    const counts: { a?: number, b: number, c?: number } = { b: 2, c: 3 };
    let text = "";
    for (const [key, value] of Object.entries(counts)) text += key + value + ";";
    assert(text == "b2;c3;", "entries with their values");
    let sum = 0;
    for (const value of Object.values(counts)) sum += value;
    assert(sum == 5, "values summed");
}

function testSpreadTuples(some: boolean) {
    const a: [string, number][] = [...(some ? [["a", 1]] : []), ["b", 2]];
    assert(a.length == (some ? 2 : 1), "spread of a conditional");
    assert(a[a.length - 1][0] == "b" && a[0][1] == (some ? 1 : 2), "its tuples");
}

function same(text: string) {
    return text;
}

function testShifted() {
    const queue = ["a" + "x", "b"], order: string[] = [];
    while (queue.length) {
        const next = queue.shift()!;
        order.push(next);
        assert(same(next).length > 0, "read after it was pushed");
        if (next == "ax") queue.push("c");
    }

    assert(joined(order) == "ax;b;c;", "order");
    const numbers = [1, 2], taken: number[] = [];
    const last = numbers.pop()!;
    taken.push(last);
    assert(last == 2 && taken[0] == 2, "a number");
}

testEntries();
testSpreadTuples(true);
testSpreadTuples(false);
testShifted();
print("done.");
