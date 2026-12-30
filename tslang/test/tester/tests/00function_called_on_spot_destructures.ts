// A function called where it is made that takes its argument apart: its parameters are of what it is given

function main() {
    assert((([a, b]) => a + b)(["x", "y"]) == "xy", "an array literal");
    const ints = [3, 1, 2];
    assert((([p, q]) => p * q)(ints) == 3, "an array of integers held by a variable");
    assert((([p, ...r]) => p + r.length)(ints) == 5, "the rest of it");
    const nums: number[] = [1.5, 2];
    assert((([p, q]) => p * q)(nums) == 3, "numbers");
    assert((({ x, y }) => x + y)({ x: 1, y: 2 }) == 3, "an object");
    const o = { name: "n", size: 2 };
    assert((({ name, size }) => name + size)(o) == "n2", "an object held by a variable");
    assert((function ([a, b]) { return a + b; })(["f", "g"]) == "fg", "a function expression");
}

main();
print("done.");
