// The methods of an array of a value known to hold one by Array.isArray; an array of numbers as any[] (#1707)

function count(x: unknown) {
    if (!Array.isArray(x)) return -1;
    let n = 0;
    x.forEach(y => { n++; });
    return n;
}

function all(x: any) {
    return Array.isArray(x) ? x.every(y => typeof y === "number") : false;
}

assert(count([1, 2]) == 2, "an array of numbers");
assert(count(["a", "b", "c"]) == 3, "an array of strings");
assert(count("ab") == -1, "not an array");
assert(all([1, 2]) && !all(["a"]) && !all(5), "every");

const held: any = [1, 2];
const boxes = held as any[];
assert(boxes.length == 2 && boxes[1] === 2, "as any[]");
print("done.");
