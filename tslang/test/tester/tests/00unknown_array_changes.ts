// push and pop of a value known to hold an array by Array.isArray change that array, whatever its elements are (#1707)

function add(x: unknown, v: unknown) {
    if (Array.isArray(x)) {
        return x.push(v);
    }

    return -1;
}

function last(x: any) {
    if (!Array.isArray(x)) return "none";
    return x.pop();
}

function main() {
    const numbers = [1, 2];
    assert(add(numbers, 3) == 3 && numbers.length == 3 && numbers[2] == 3, "push to an array of numbers");
    assert(last(numbers) === 3 && numbers.length == 2, "pop");

    const texts = ["a"];
    add(texts, "b");
    assert(texts.length == 2 && texts[1] == "b" && last(texts) === "b", "an array of strings");

    const any: any[] = [1];
    add(any, "x");
    assert(any.length == 2 && any[1] === "x", "an any[]");

    const held: any = [1, 2];
    if (Array.isArray(held)) {
        held.push(3, 4);
        assert(held.length == 4 && held[3] === 4, "two values");
        held.length = 1;
        assert(held.length == 1 && held[0] === 1, "a smaller length");
    }

    let threw = false;
    try {
        add(numbers, "text");
    } catch (e) {
        threw = true;
    }

    assert(threw && numbers.length == 2, "a string into an array of numbers");

    const empty: number[] = [];
    assert(last(empty) === undefined && add("a", 1) == -1, "an empty array, and no array");
}

main();
print("done.");
