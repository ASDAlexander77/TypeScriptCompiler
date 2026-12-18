// #1848: the key of `for (let k in a)` over an array is a string (#1792), but one read only as the index of that
// same array or string (`a[k]`, `this.items[k]`, `s[k]`) is the index itself: the loop no longer makes a string at
// each step and reads it back as a number. Wherever the key is read as a value it is still the string.
class Bag {
    items: number[] = [10, 20, 30];

    total() {
        let t: number = 0;
        for (let i in this.items) t += this.items[i];
        return t;
    }

    bump() {
        for (const i in this.items) this.items[i] = this.items[i] + 1;
    }
}

function main() {
    const a = [1, 2, 3, 4];

    // only indexing the array: the same elements as with string keys
    let sum: number = 0;
    for (let i in a) sum += a[i];
    assert(sum == 10, "sum");

    for (const i in a) a[i] = a[i] * 2;
    assert(a[3] == 8, "store");

    const bag = new Bag();
    bag.bump();
    assert(bag.total() == 63, "this.items");

    const s = "abc";
    let joined = "";
    for (let i in s) joined += s[i];
    assert(joined == "abc", "string");

    // read as a value: a string, as in JavaScript
    let keys = "";
    for (let i in a) keys += i + "|";
    assert(keys == "0|1|2|3|", "concatenated");

    let found = false;
    for (let i in a) {
        if (i === "2") found = true;
        sum += a[i];
    }
    assert(found, "compared");

    let typed = "";
    for (const i in a) typed = typeof i;
    assert(typed == "string", "typeof");

    // another array indexed with it: the key is still the string
    const b = [5, 6, 7, 8];
    let other: number = 0;
    for (let i in a) other += b[i];
    assert(other == 26, "other array");

    // the iterated name declared again in the body: its `a[i]` is not the array iterated
    let shadowed = "";
    for (let i in a) {
        const a = ["x", "y", "z", "w"];
        shadowed += a[i];
    }
    assert(shadowed == "xyzw", "shadowed");

    // a closure that reads it, and one that only indexes
    const readers: (() => string)[] = [];
    for (let i in a) readers.push(() => i);
    assert(readers[2]() == "2", "captured");

    const getters: (() => number)[] = [];
    for (let i in a) getters.push(() => a[i]);
    assert(getters[1]() == 4, "captured index");

    print("done.");
}
