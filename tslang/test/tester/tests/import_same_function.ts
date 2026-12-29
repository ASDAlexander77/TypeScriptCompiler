// A function given as another function type is an adapter that calls it, and `===` looks through it - an adapter of
// another file of the program, or of a shared library, was not known for one (#2723).
import { plusOne, adapted, adaptedTwice, same, sameAsPlusOne } from './export_same_function'

function twice(x: number): number {
    return x * 2;
}

function thrice(x: number): number {
    return x * 3;
}

function main() {
    const here: (x: number, y: number) => void = plusOne;
    assert(adapted() === here, "adapted there and here");
    assert(adapted() === adapted(), "adapted there");
    assert(!(adapted() !== here), "not equal");

    const twiceHere: (x: number, y: number, z: number) => void = here;
    assert(adaptedTwice() === twiceHere, "an adapter of an adapter");

    const first: (x: number) => void = twice;
    const second: (x: number) => void = twice;
    const other: (x: number) => void = thrice;
    assert(same(first, second), "adapted here, compared there");
    assert(same(twice, first), "adapted by the call");
    assert(!same(first, other), "of different functions");
    assert(!same(twice, thrice), "of different functions, by the call");
    assert(!same(first, plusOne), "one of each");

    assert(sameAsPlusOne(plusOne), "with its own");
    assert(!sameAsPlusOne(twice), "with one of here");
    print("done.");
}
