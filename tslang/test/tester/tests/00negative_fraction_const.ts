// #2579: a module's or a namespace's const of a negative number with a fraction (`-2.5`, `-3.0`) was read without
// its minus: the folded constant kept the type of the literal 2.5, and such a const is read as its type's value.
const ZOOM = -2.5;
const WHOLE = -3.0;
const TYPED: number = -2.5;
const PLUS = +2.5;
const TWICE = -(-2.5);
const INVERTED = ~5;
export const SHARED = -0.125;

namespace Limits {
    export const LOW = -1.5;
    export const HIGH = 1.5;
}

class Camera {
    static readonly NEAR = -0.25;
    depth = -7.5;
}

function half(x = -0.5) { return x; }

function main() {
    assert(ZOOM == -2.5, "a module const");
    assert(ZOOM * 2.0 == -5, "used in an expression");
    assert(ZOOM < 0, "its sign");
    assert(WHOLE == -3, "a whole number written with a fraction");
    assert(TYPED == -2.5, "with a type");
    assert(PLUS == 2.5, "plus");
    assert(TWICE == 2.5, "negated twice");
    assert(INVERTED == -6, "inverted");
    assert(SHARED == -0.125, "exported");
    assert(Limits.LOW == -1.5 && Limits.HIGH == 1.5, "of a namespace");
    assert(Limits.LOW + Limits.HIGH == 0, "the two together");
    assert(Camera.NEAR == -0.25, "a static field");
    assert(new Camera().depth == -7.5, "a field");
    assert(half() == -0.5, "a default");

    const local = -4.75;
    assert(local == -4.75, "a local const");
    const list = [-1.5, ZOOM, Limits.LOW];
    assert(list[0] + list[1] + list[2] == -5.5, "in an array");
    assert(`${ZOOM} ${WHOLE} ${Limits.LOW}` == "-2.5 -3 -1.5", "as text");

    const pick = (): number => ZOOM;
    assert(pick() == -2.5, "read in a closure");

    print("done.");
}
