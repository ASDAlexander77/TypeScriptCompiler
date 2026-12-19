// An array of function literals given where an array of a function type is expected (a closure each, `F[]`): each element
// is made one, as a function given for a closure is (#1991: "cast from array type ... is not supported"). Not -mm=own,
// where the new array's elements are a second reference to the old one's.
type F = (x: number) => number;

function compose(fs: F[]) {
    let x: number = 5;
    for (const f of fs) x = f(x);
    return x;
}

function main() {
    const fs = [(x: number) => x + 1, (x: number) => x * 2];
    assert(compose(fs) == 12, "a variable");
    assert(compose([(x: number) => x - 5]) == 0, "a literal");
    print("done.");
}
