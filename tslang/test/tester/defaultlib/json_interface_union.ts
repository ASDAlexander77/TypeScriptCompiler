// not own: JSON.stringify of an interface waits for the default library after alpha159 there (#1740)
// JSON.stringify of a union of interfaces (#1744)
interface A {
    a: number;
}

interface B {
    b: string;
}

function main() {
    const a: A = { a: 1 };
    const b: B = { b: "x" };
    const two: (A | B)[] = [a, b];
    assert(JSON.stringify(two) == '[{"a":1},{"b":"x"}]', "two interfaces");
    const x: A = { a: 2 };
    const mixed: (A | number | string)[] = [x, 5, "q"];
    assert(JSON.stringify(mixed) == '[{"a":2},5,"q"]', "an interface beside others");
    print("done.");
}
