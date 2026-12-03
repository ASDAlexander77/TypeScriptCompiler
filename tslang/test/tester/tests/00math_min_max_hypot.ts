// Math.min, Math.max and Math.hypot of any number of arguments (or of a spread number[]) are compiled as they are,
// not as a call with an array of the arguments (which a GPU kernel cannot make): JavaScript's results, edge cases
// included. They need no default library (the suite runs without one).

function isNegativeZero(v: number) {
    return v == 0 && 1 / v < 0;
}

function main() {
    // min and max
    assert(Math.min(1, 2) == 1 && Math.min(2, 1) == 1, "min");
    assert(Math.max(1, 2) == 2 && Math.max(2, 1) == 2, "max");
    assert(Math.min(3, -1, 2) == -1 && Math.max(3, -1, 2) == 3, "three arguments");
    assert(isNegativeZero(Math.min(0, -0)) && isNegativeZero(Math.min(-0, 0)), "min: -0 is below 0");
    assert(!isNegativeZero(Math.max(0, -0)) && !isNegativeZero(Math.max(-0, 0)), "max: 0 is above -0");
    assert(isNegativeZero(Math.min(-0, -0)) && !isNegativeZero(Math.min(0, 0)), "min of equal zeros");
    assert(isNaN(Math.min(NaN, 1)) && isNaN(Math.min(1, NaN)) && isNaN(Math.max(2, 1, NaN)), "a NaN makes it NaN");
    assert(Math.min(-Infinity, 1) == -Infinity && Math.max(Infinity, 1) == Infinity, "infinities");

    // integers and floats
    const i: int = 7;
    const j: int = -3;
    assert(Math.min(i, j) == -3 && Math.max(i, j) == 7, "ints");
    const f: float = 1.5;
    const g: float = 2.25;
    assert(Math.min(f, g) == 1.5 && Math.max(f, g) == 2.25, "floats");
    assert(isNegativeZero(Math.min(<float>0, <float>-0)), "float -0");

    // hypot
    assert(Math.hypot(3, 4) == 5 && Math.hypot(-3, -4) == 5, "hypot");
    assert(Math.hypot(1, 2, 2) == 3, "hypot of three");
    // Node's values
    assert(Math.hypot(1e200, 1e200) == 1.414213562373095e200, "no overflow");
    assert(Math.hypot(3e-200, 4e-200) == 5e-200 && Math.hypot(1e-200, 1e-200) == 1.414213562373095e-200, "no underflow");
    assert(Math.hypot(Infinity, NaN) == Infinity && Math.hypot(NaN, -Infinity) == Infinity, "Infinity beats NaN");
    assert(isNaN(Math.hypot(NaN, 1)), "NaN");
    assert(Math.hypot(-0, -0) == 0 && !isNegativeZero(Math.hypot(-0, -0)), "+0");
    assert(Math.hypot(i, j) == 7.615773105863909, "ints");

    // any number of arguments, and a spread number[] (Node's values)
    assert(Math.min(5, 2, 8, 1, 9) == 1 && Math.max(5, 2, 8, 1, 9) == 9, "five");
    assert(isNaN(Math.min(1, NaN, 3, 4)) && isNegativeZero(Math.min(0, 0, -0, 0)), "five: NaN, -0");
    assert(Math.min() == Infinity && Math.max() == -Infinity && Math.hypot() == 0, "of none");
    assert(Math.min(i) == 7 && Math.max(j) == -3 && Math.hypot(j) == 3, "of one");
    assert(Math.hypot(1, 2, 2, 4) == 5 && Math.hypot(3, 4, 12, 84, 0) == 85, "hypot of more");
    assert(Math.hypot(3, -1, 7, 2) == 7.937253933193772, "hypot of four, one rounding");
    assert(Math.hypot(1e200, 1e200, 1e200, 1e200) == 2e200, "hypot of four, no overflow");
    assert(Math.hypot(NaN, 1, 2, Infinity) == Infinity && isNaN(Math.hypot(1, 2, 3, NaN)), "hypot of four: Infinity, NaN");
    const values: number[] = [3, -1, 7, 2];
    const none: number[] = [];
    assert(Math.min(...values) == -1 && Math.max(...values) == 7, "spread");
    assert(Math.hypot(...values) == 7.937253933193772, "hypot of a spread");
    assert(Math.min(...none) == Infinity && Math.max(...none) == -Infinity && Math.hypot(...none) == 0, "spread of none");

    print("done.");
}
