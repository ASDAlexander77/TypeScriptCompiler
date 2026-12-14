// A type alias whose type parameter is constrained by the alias itself (`D extends Shared<I, D>`): testing the constraint
// resolved the alias again, which tested the constraint again, until the stack overflowed (tsc's
// circularlySimplifyingConditionalTypesNoCrash). Inside its own test the constraint is met, as TypeScript defers it.
type Shared<I, D extends Shared<I, D>> = { [P in keyof D]: D[P] };
type Pick2<T, D extends Pick2<T, D>> = { [P in keyof D]: T };

function main() {
    const x: Shared<number, { a: number; b: string }> = { a: 1, b: "two" };
    print(x.a, x.b);
    const y: Pick2<string, { k: number }> = { k: "kay" };
    print(y.k);
    print("done.");
}
