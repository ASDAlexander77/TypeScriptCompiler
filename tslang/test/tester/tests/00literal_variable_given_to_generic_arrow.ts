// An untyped object literal's variable given to a generic arrow declared after it: the look-ahead for the fields its uses
// type as number (#1316) read the arrow's parameter type `R`, which names a type parameter out of its scope - a crash (tsc's
// mappedTypeInferenceAliasSubstitution). A generic function value's parameters are not read there.
type Field<A extends string, R> = { [K in A]: R };

function main() {
    const v = { test: 5 };
    const id = <R>(x: R): R => x;
    const r = id(v);
    print(r.test);

    const w = { test: { smth: 7 } };
    const f = <A extends string, B extends string, R>(x: Field<A, Field<B, R>>): number => 1;
    print(f(w));
    print("done.");
}
