// A `number` made a 32-bit integer in a loop (#2530), `s ^= a[i]`, `(a[i] * 8) | 0`, `Math.floor(a[i])` as an int: a vector
// of them is converted at once when each is inside 32 bits, and one by one - through 64 bits, wrapping as JavaScript's
// ToInt32 - when one is not (NumberToIntPass; `Math.floor` of them in 00number_to_int_dl.ts). And `(a / 10) | 0` of whole numbers (#2531) is the integers' quotient
// (IntegerSumPass). quick-shapes-ir.cmake reads the IR; main holds every form against what Node gives, each number
// that does not fit at a place of its own in a vector and in what is left over. (A number of 2^63 or more is 0 as an
// integer here, #2532: Node was asked with 0 in its place.)

export function xorAll(a: number[], n: int): int {
    let s = 0;
    for (let i = 0; i < n; i++) s ^= a[i];
    return s;
}

export function sumOfParts(a: number[], n: int): int {
    let s = 0;
    for (let i = 0; i < n; i++) s = (s + ((a[i] * 8) | 0)) | 0;
    return s;
}

export function wholeInto(a: number[], o: number[], n: int): void {
    for (let i = 0; i < n; i++) o[i] = a[i] | 0;
}

// (a / b) | 0 of whole numbers (#2531)
export function byTen(x: int): int {
    return (x / 10) | 0;
}

export function byMinusThree(x: int): int {
    return (x / -3) | 0;
}

export function byTwo(x: int): int {
    return (x / 2) | 0;
}

export function byMinusOne(x: int): int {
    return (x / -1) | 0;
}

export function byLarge(x: int): int {
    return (x / 1000000007) | 0;
}

// (a whole number past 32 bits: divided in 64)
export function wideByThree(x: int): int {
    return ((x + 4294967296) / 3) | 0;
}

export function middle(a: number[], i: int): int {
    return ((a.length + i) / 2) | 0;
}

export function quotients(o: number[], n: int): void {
    for (let i = 0; i < n; i++) o[i] = ((i * 37 - 5000) / 7) | 0;
}

// not whole: left as it is
export function halfOfNumber(x: number): int {
    return (x / 2) | 0;
}

function make(n: int, at: int, special: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i == at ? special : ((i * 7) % 23) * 0.75 - 8);
    return a;
}

function sig(a: number[]): number {
    let s: number = a.length * 1000000;
    for (let i = 0; i < a.length; i++) s += a[i] * (i + 1);
    return s;
}

function whole(a: number[], n: int): number { const o = make(n, -1, 0); wholeInto(a, o, n); return sig(o); }
function quotientsOf(n: int): number { const o = make(n, -1, 0); quotients(o, n); return sig(o); }

function main() {
    const zero: number = 0;
    assert(xorAll(make(0, -1, 0), 0) == 0, "xorAll(make(0, -1, 0), 0)");
    assert(sumOfParts(make(0, -1, 0), 0) == 0, "sumOfParts(make(0, -1, 0), 0)");
    assert(whole(make(0, -1, 0), 0) == 0, "whole(make(0, -1, 0), 0)");
    assert(xorAll(make(1, -1, 0), 1) == -8, "xorAll(make(1, -1, 0), 1)");
    assert(sumOfParts(make(1, -1, 0), 1) == -64, "sumOfParts(make(1, -1, 0), 1)");
    assert(whole(make(1, -1, 0), 1) == 999992, "whole(make(1, -1, 0), 1)");
    assert(xorAll(make(3, -1, 0), 3) == 4, "xorAll(make(3, -1, 0), 3)");
    assert(sumOfParts(make(3, -1, 0), 3) == -66, "sumOfParts(make(3, -1, 0), 3)");
    assert(whole(make(3, -1, 0), 3) == 2999994, "whole(make(3, -1, 0), 3)");
    assert(xorAll(make(4, -1, 0), 4) == 3, "xorAll(make(4, -1, 0), 4)");
    assert(sumOfParts(make(4, -1, 0), 4) == -4, "sumOfParts(make(4, -1, 0), 4)");
    assert(whole(make(4, -1, 0), 4) == 4000022, "whole(make(4, -1, 0), 4)");
    assert(xorAll(make(7, -1, 0), 7) == -8, "xorAll(make(7, -1, 0), 7)");
    assert(sumOfParts(make(7, -1, 0), 7) == 20, "sumOfParts(make(7, -1, 0), 7)");
    assert(whole(make(7, -1, 0), 7) == 7000050, "whole(make(7, -1, 0), 7)");
    assert(xorAll(make(8, -1, 0), 8) == 3, "xorAll(make(8, -1, 0), 8)");
    assert(sumOfParts(make(8, -1, 0), 8) == -26, "sumOfParts(make(8, -1, 0), 8)");
    assert(whole(make(8, -1, 0), 8) == 8000010, "whole(make(8, -1, 0), 8)");
    assert(xorAll(make(9, -1, 0), 9) == 3, "xorAll(make(9, -1, 0), 9)");
    assert(sumOfParts(make(9, -1, 0), 9) == -30, "sumOfParts(make(9, -1, 0), 9)");
    assert(whole(make(9, -1, 0), 9) == 9000010, "whole(make(9, -1, 0), 9)");
    assert(xorAll(make(31, -1, 0), 31) == 12, "xorAll(make(31, -1, 0), 31)");
    assert(sumOfParts(make(31, -1, 0), 31) == 20, "sumOfParts(make(31, -1, 0), 31)");
    assert(whole(make(31, -1, 0), 31) == 31000085, "whole(make(31, -1, 0), 31)");
    assert(xorAll(make(64, -1, 0), 64) == 11, "xorAll(make(64, -1, 0), 64)");
    assert(sumOfParts(make(64, -1, 0), 64) == 122, "sumOfParts(make(64, -1, 0), 64)");
    assert(whole(make(64, -1, 0), 64) == 64000641, "whole(make(64, -1, 0), 64)");
    assert(xorAll(make(100, -1, 0), 100) == 3, "xorAll(make(100, -1, 0), 100)");
    assert(sumOfParts(make(100, -1, 0), 100) == 158, "sumOfParts(make(100, -1, 0), 100)");
    assert(whole(make(100, -1, 0), 100) == 100001000, "whole(make(100, -1, 0), 100)");
    assert(xorAll(make(64, 0, 0.5), 64) == -13, "xorAll(make(64, 0, 0.5), 64)");
    assert(sumOfParts(make(64, 0, 0.5), 64) == 190, "sumOfParts(make(64, 0, 0.5), 64)");
    assert(whole(make(64, 0, 0.5), 64) == 64000649, "whole(make(64, 0, 0.5), 64)");
    assert(xorAll(make(67, 64, 0.5), 67) == -12, "xorAll(make(67, 64, 0.5), 67)");
    assert(sumOfParts(make(67, 64, 0.5), 67) == 118, "sumOfParts(make(67, 64, 0.5), 67)");
    assert(whole(make(67, 64, 0.5), 67) == 67000569, "whole(make(67, 64, 0.5), 67)");
    assert(xorAll(make(5, 0, 0.5), 5) == 7, "xorAll(make(5, 0, 0.5), 5)");
    assert(sumOfParts(make(5, 0, 0.5), 5) == 30, "sumOfParts(make(5, 0, 0.5), 5)");
    assert(whole(make(5, 0, 0.5), 5) == 5000010, "whole(make(5, 0, 0.5), 5)");
    assert(xorAll(make(64, 5, -0.5), 64) == 10, "xorAll(make(64, 5, -0.5), 64)");
    assert(sumOfParts(make(64, 5, -0.5), 64) == 110, "sumOfParts(make(64, 5, -0.5), 64)");
    assert(whole(make(64, 5, -0.5), 64) == 64000635, "whole(make(64, 5, -0.5), 64)");
    assert(xorAll(make(67, 65, -0.5), 67) == -15, "xorAll(make(67, 65, -0.5), 67)");
    assert(sumOfParts(make(67, 65, -0.5), 67) == 68, "sumOfParts(make(67, 65, -0.5), 67)");
    assert(whole(make(67, 65, -0.5), 67) == 67000239, "whole(make(67, 65, -0.5), 67)");
    assert(xorAll(make(5, 1, -0.5), 5) == 1, "xorAll(make(5, 1, -0.5), 5)");
    assert(sumOfParts(make(5, 1, -0.5), 5) == -20, "sumOfParts(make(5, 1, -0.5), 5)");
    assert(whole(make(5, 1, -0.5), 5) == 5000006, "whole(make(5, 1, -0.5), 5)");
    assert(xorAll(make(64, 10, 2147483647), 64) == -2147483635, "xorAll(make(64, 10, 2147483647), 64)");
    assert(sumOfParts(make(64, 10, 2147483647), 64) == 172, "sumOfParts(make(64, 10, 2147483647), 64)");
    assert(whole(make(64, 10, 2147483647), 64) == 23686320835, "whole(make(64, 10, 2147483647), 64)");
    assert(xorAll(make(67, 66, 2147483647), 67) == 2147483633, "xorAll(make(67, 66, 2147483647), 67)");
    assert(sumOfParts(make(67, 66, 2147483647), 67) == 160, "sumOfParts(make(67, 66, 2147483647), 67)");
    assert(whole(make(67, 66, 2147483647), 67) == 143948405320, "whole(make(67, 66, 2147483647), 67)");
    assert(xorAll(make(5, 2, 2147483647), 5) == -2147483646, "xorAll(make(5, 2, 2147483647), 5)");
    assert(sumOfParts(make(5, 2, 2147483647), 5) == -66, "sumOfParts(make(5, 2, 2147483647), 5)");
    assert(whole(make(5, 2, 2147483647), 5) == 6447450937, "whole(make(5, 2, 2147483647), 5)");
    assert(xorAll(make(64, 15, 2147483647.9), 64) == 2147483637, "xorAll(make(64, 15, 2147483647.9), 64)");
    assert(sumOfParts(make(64, 15, 2147483647.9), 64) == 107, "sumOfParts(make(64, 15, 2147483647.9), 64)");
    assert(whole(make(64, 15, 2147483647.9), 64) == 34423738977, "whole(make(64, 15, 2147483647.9), 64)");
    assert(xorAll(make(67, 64, 2147483647.9), 67) == -2147483637, "xorAll(make(67, 64, 2147483647.9), 67)");
    assert(sumOfParts(make(67, 64, 2147483647.9), 67) == 113, "sumOfParts(make(67, 64, 2147483647.9), 67)");
    assert(whole(make(67, 64, 2147483647.9), 67) == 139653437624, "whole(make(67, 64, 2147483647.9), 67)");
    assert(xorAll(make(5, 3, 2147483647.9), 5) == -2147483641, "xorAll(make(5, 3, 2147483647.9), 5)");
    assert(sumOfParts(make(5, 3, 2147483647.9), 5) == -101, "sumOfParts(make(5, 3, 2147483647.9), 5)");
    assert(whole(make(5, 3, 2147483647.9), 5) == 8594934562, "whole(make(5, 3, 2147483647.9), 5)");
    assert(xorAll(make(64, 20, 2147483648), 64) == 2147483633, "xorAll(make(64, 20, 2147483648), 64)");
    assert(sumOfParts(make(64, 20, 2147483648), 64) == 174, "sumOfParts(make(64, 20, 2147483648), 64)");
    assert(whole(make(64, 20, 2147483648), 64) == -45033155841, "whole(make(64, 20, 2147483648), 64)");
    assert(xorAll(make(67, 65, 2147483648), 67) == 2147483633, "xorAll(make(67, 65, 2147483648), 67)");
    assert(sumOfParts(make(67, 65, 2147483648), 67) == 72, "sumOfParts(make(67, 65, 2147483648), 67)");
    assert(whole(make(67, 65, 2147483648), 67) == -141666920529, "whole(make(67, 65, 2147483648), 67)");
    assert(xorAll(make(5, 4, 2147483648), 5) == -2147483645, "xorAll(make(5, 4, 2147483648), 5)");
    assert(sumOfParts(make(5, 4, 2147483648), 5) == -4, "sumOfParts(make(5, 4, 2147483648), 5)");
    assert(whole(make(5, 4, 2147483648), 5) == -10732418218, "whole(make(5, 4, 2147483648), 5)");
    assert(xorAll(make(64, 25, -2147483648), 64) == -2147483639, "xorAll(make(64, 25, -2147483648), 64)");
    assert(sumOfParts(make(64, 25, -2147483648), 64) == 102, "sumOfParts(make(64, 25, -2147483648), 64)");
    assert(whole(make(64, 25, -2147483648), 64) == -55770574259, "whole(make(64, 25, -2147483648), 64)");
    assert(xorAll(make(67, 66, -2147483648), 67) == -2147483634, "xorAll(make(67, 66, -2147483648), 67)");
    assert(sumOfParts(make(67, 66, -2147483648), 67) == 168, "sumOfParts(make(67, 66, -2147483648), 67)");
    assert(whole(make(67, 66, -2147483648), 67) == -143814403445, "whole(make(67, 66, -2147483648), 67)");
    assert(xorAll(make(5, 0, -2147483648), 5) == -2147483641, "xorAll(make(5, 0, -2147483648), 5)");
    assert(sumOfParts(make(5, 0, -2147483648), 5) == 26, "sumOfParts(make(5, 0, -2147483648), 5)");
    assert(whole(make(5, 0, -2147483648), 5) == -2142483638, "whole(make(5, 0, -2147483648), 5)");
    assert(xorAll(make(64, 30, -2147483648.9), 64) == 2147483632, "xorAll(make(64, 30, -2147483648.9), 64)");
    assert(sumOfParts(make(64, 30, -2147483648.9), 64) == 161, "sumOfParts(make(64, 30, -2147483648.9), 64)");
    assert(whole(make(64, 30, -2147483648.9), 64) == -66507992292, "whole(make(64, 30, -2147483648.9), 64)");
    assert(xorAll(make(67, 64, -2147483648.9), 67) == 2147483636, "xorAll(make(67, 64, -2147483648.9), 67)");
    assert(sumOfParts(make(67, 64, -2147483648.9), 67) == 107, "sumOfParts(make(67, 64, -2147483648.9), 67)");
    assert(whole(make(67, 64, -2147483648.9), 67) == -139519436551, "whole(make(67, 64, -2147483648.9), 67)");
    assert(xorAll(make(5, 1, -2147483648.9), 5) == -2147483647, "xorAll(make(5, 1, -2147483648.9), 5)");
    assert(sumOfParts(make(5, 1, -2147483648.9), 5) == -23, "sumOfParts(make(5, 1, -2147483648.9), 5)");
    assert(whole(make(5, 1, -2147483648.9), 5) == -4289967290, "whole(make(5, 1, -2147483648.9), 5)");
    assert(xorAll(make(64, 35, -2147483649), 64) == 2147483639, "xorAll(make(64, 35, -2147483649), 64)");
    assert(sumOfParts(make(64, 35, -2147483649), 64) == 88, "sumOfParts(make(64, 35, -2147483649), 64)");
    assert(whole(make(64, 35, -2147483649), 64) == 77373411825, "whole(make(64, 35, -2147483649), 64)");
    assert(xorAll(make(67, 65, -2147483649), 67) == -2147483634, "xorAll(make(67, 65, -2147483649), 67)");
    assert(sumOfParts(make(67, 65, -2147483649), 67) == 64, "sumOfParts(make(67, 65, -2147483649), 67)");
    assert(whole(make(67, 65, -2147483649), 67) == 141800920941, "whole(make(67, 65, -2147483649), 67)");
    assert(xorAll(make(5, 2, -2147483649), 5) == -2147483646, "xorAll(make(5, 2, -2147483649), 5)");
    assert(sumOfParts(make(5, 2, -2147483649), 5) == -66, "sumOfParts(make(5, 2, -2147483649), 5)");
    assert(whole(make(5, 2, -2147483649), 5) == 6447450937, "whole(make(5, 2, -2147483649), 5)");
    assert(xorAll(make(64, 40, 3000000000), 64) == 1294967280, "xorAll(make(64, 40, 3000000000), 64)");
    assert(sumOfParts(make(64, 40, 3000000000), 64) == -1769803614, "sumOfParts(make(64, 40, 3000000000), 64)");
    assert(whole(make(64, 40, 3000000000), 64) == -53029658290, "whole(make(64, 40, 3000000000), 64)");
    assert(xorAll(make(67, 66, 3000000000), 67) == -1294967282, "xorAll(make(67, 66, 3000000000), 67)");
    assert(sumOfParts(make(67, 66, 3000000000), 67) == -1769803608, "sumOfParts(make(67, 66, 3000000000), 67)");
    assert(whole(make(67, 66, 3000000000), 67) == -86695807861, "whole(make(67, 66, 3000000000), 67)");
    assert(xorAll(make(5, 3, 3000000000), 5) == 1294967288, "xorAll(make(5, 3, 3000000000), 5)");
    assert(sumOfParts(make(5, 3, 3000000000), 5) == -1769803876, "sumOfParts(make(5, 3, 3000000000), 5)");
    assert(whole(make(5, 3, 3000000000), 5) == -5174869210, "whole(make(5, 3, 3000000000), 5)");
    assert(xorAll(make(64, 45, -3000000000), 64) == 1294967311, "xorAll(make(64, 45, -3000000000), 64)");
    assert(sumOfParts(make(64, 45, -3000000000), 64) == 1769803866, "sumOfParts(make(64, 45, -3000000000), 64)");
    assert(whole(make(64, 45, -3000000000), 64) == 59632496073, "whole(make(64, 45, -3000000000), 64)");
    assert(xorAll(make(67, 64, -3000000000), 67) == -1294967308, "xorAll(make(67, 64, -3000000000), 67)");
    assert(sumOfParts(make(67, 64, -3000000000), 67) == 1769803890, "sumOfParts(make(67, 64, -3000000000), 67)");
    assert(whole(make(67, 64, -3000000000), 67) == 84239874809, "whole(make(67, 64, -3000000000), 67)");
    assert(xorAll(make(5, 4, -3000000000), 5) == 1294967299, "xorAll(make(5, 4, -3000000000), 5)");
    assert(sumOfParts(make(5, 4, -3000000000), 5) == 1769803772, "sumOfParts(make(5, 4, -3000000000), 5)");
    assert(whole(make(5, 4, -3000000000), 5) == 6479836502, "whole(make(5, 4, -3000000000), 5)");
    assert(xorAll(make(64, 50, 4294967301.7), 64) == -14, "xorAll(make(64, 50, 4294967301.7), 64)");
    assert(sumOfParts(make(64, 50, 4294967301.7), 64) == 201, "sumOfParts(make(64, 50, 4294967301.7), 64)");
    assert(whole(make(64, 50, 4294967301.7), 64) == 64001100, "whole(make(64, 50, 4294967301.7), 64)");
    assert(xorAll(make(67, 65, 4294967301.7), 67) == -12, "xorAll(make(67, 65, 4294967301.7), 67)");
    assert(sumOfParts(make(67, 65, 4294967301.7), 67) == 117, "sumOfParts(make(67, 65, 4294967301.7), 67)");
    assert(whole(make(67, 65, 4294967301.7), 67) == 67000569, "whole(make(67, 65, 4294967301.7), 67)");
    assert(xorAll(make(5, 0, 4294967301.7), 5) == 2, "xorAll(make(5, 0, 4294967301.7), 5)");
    assert(sumOfParts(make(5, 0, 4294967301.7), 5) == 71, "sumOfParts(make(5, 0, 4294967301.7), 5)");
    assert(whole(make(5, 0, 4294967301.7), 5) == 5000015, "whole(make(5, 0, 4294967301.7), 5)");
    assert(xorAll(make(64, 55, -4294967301.2), 64) == -12, "xorAll(make(64, 55, -4294967301.2), 64)");
    assert(sumOfParts(make(64, 55, -4294967301.2), 64) == 43, "sumOfParts(make(64, 55, -4294967301.2), 64)");
    assert(whole(make(64, 55, -4294967301.2), 64) == 64000137, "whole(make(64, 55, -4294967301.2), 64)");
    assert(xorAll(make(67, 66, -4294967301.2), 67) == -11, "xorAll(make(67, 66, -4294967301.2), 67)");
    assert(sumOfParts(make(67, 66, -4294967301.2), 67) == 127, "sumOfParts(make(67, 66, -4294967301.2), 67)");
    assert(whole(make(67, 66, -4294967301.2), 67) == 67000636, "whole(make(67, 66, -4294967301.2), 67)");
    assert(xorAll(make(5, 1, -4294967301.2), 5) == -6, "xorAll(make(5, 1, -4294967301.2), 5)");
    assert(sumOfParts(make(5, 1, -4294967301.2), 5) == -57, "sumOfParts(make(5, 1, -4294967301.2), 5)");
    assert(whole(make(5, 1, -4294967301.2), 5) == 4999996, "whole(make(5, 1, -4294967301.2), 5)");
    assert(xorAll(make(64, 60, 9007199254740994), 64) == -12, "xorAll(make(64, 60, 9007199254740994), 64)");
    assert(sumOfParts(make(64, 60, 9007199254740994), 64) == 166, "sumOfParts(make(64, 60, 9007199254740994), 64)");
    assert(whole(make(64, 60, 9007199254740994), 64) == 64000946, "whole(make(64, 60, 9007199254740994), 64)");
    assert(xorAll(make(67, 64, 9007199254740994), 67) == -10, "xorAll(make(67, 64, 9007199254740994), 67)");
    assert(sumOfParts(make(67, 64, 9007199254740994), 67) == 130, "sumOfParts(make(67, 64, 9007199254740994), 67)");
    assert(whole(make(67, 64, 9007199254740994), 67) == 67000699, "whole(make(67, 64, 9007199254740994), 67)");
    assert(xorAll(make(5, 2, 9007199254740994), 5) == -1, "xorAll(make(5, 2, 9007199254740994), 5)");
    assert(sumOfParts(make(5, 2, 9007199254740994), 5) == -42, "sumOfParts(make(5, 2, 9007199254740994), 5)");
    assert(whole(make(5, 2, 9007199254740994), 5) == 5000002, "whole(make(5, 2, 9007199254740994), 5)");
    assert(xorAll(make(64, 1, 1e20), 64) == -11, "xorAll(make(64, 1, 1e20), 64)");
    assert(sumOfParts(make(64, 1, 1e20), 64) == 144, "sumOfParts(make(64, 1, 1e20), 64)");
    assert(whole(make(64, 1, 1e20), 64) == 64000645, "whole(make(64, 1, 1e20), 64)");
    assert(xorAll(make(67, 65, 1e20), 67) == -15, "xorAll(make(67, 65, 1e20), 67)");
    assert(sumOfParts(make(67, 65, 1e20), 67) == 72, "sumOfParts(make(67, 65, 1e20), 67)");
    assert(whole(make(67, 65, 1e20), 67) == 67000239, "whole(make(67, 65, 1e20), 67)");
    assert(xorAll(make(5, 3, 1e20), 5) == -8, "xorAll(make(5, 3, 1e20), 5)");
    assert(sumOfParts(make(5, 3, 1e20), 5) == -100, "sumOfParts(make(5, 3, 1e20), 5)");
    assert(whole(make(5, 3, 1e20), 5) == 4999974, "whole(make(5, 3, 1e20), 5)");
    assert(xorAll(make(64, 6, -1e20), 64) == 13, "xorAll(make(64, 6, -1e20), 64)");
    assert(sumOfParts(make(64, 6, -1e20), 64) == 72, "sumOfParts(make(64, 6, -1e20), 64)");
    assert(whole(make(64, 6, -1e20), 64) == 64000599, "whole(make(64, 6, -1e20), 64)");
    assert(xorAll(make(67, 66, -1e20), 67) == 14, "xorAll(make(67, 66, -1e20), 67)");
    assert(sumOfParts(make(67, 66, -1e20), 67) == 168, "sumOfParts(make(67, 66, -1e20), 67)");
    assert(whole(make(67, 66, -1e20), 67) == 67000971, "whole(make(67, 66, -1e20), 67)");
    assert(xorAll(make(5, 4, -1e20), 5) == 3, "xorAll(make(5, 4, -1e20), 5)");
    assert(sumOfParts(make(5, 4, -1e20), 5) == -4, "sumOfParts(make(5, 4, -1e20), 5)");
    assert(whole(make(5, 4, -1e20), 5) == 5000022, "whole(make(5, 4, -1e20), 5)");
    assert(xorAll(make(64, 11, 9223372036854775808), 64) == -11, "xorAll(make(64, 11, 9223372036854775808), 64)");
    assert(sumOfParts(make(64, 11, 9223372036854775808), 64) == 138, "sumOfParts(make(64, 11, 9223372036854775808), 64)");
    assert(whole(make(64, 11, 9223372036854775808), 64) == 64000665, "whole(make(64, 11, 9223372036854775808), 64)");
    assert(xorAll(make(67, 64, 9223372036854775808), 67) == -12, "xorAll(make(67, 64, 9223372036854775808), 67)");
    assert(sumOfParts(make(67, 64, 9223372036854775808), 67) == 114, "sumOfParts(make(67, 64, 9223372036854775808), 67)");
    assert(whole(make(67, 64, 9223372036854775808), 67) == 67000569, "whole(make(67, 64, 9223372036854775808), 67)");
    assert(xorAll(make(5, 0, 9223372036854775808), 5) == 7, "xorAll(make(5, 0, 9223372036854775808), 5)");
    assert(sumOfParts(make(5, 0, 9223372036854775808), 5) == 26, "sumOfParts(make(5, 0, 9223372036854775808), 5)");
    assert(whole(make(5, 0, 9223372036854775808), 5) == 5000010, "whole(make(5, 0, 9223372036854775808), 5)");
    assert(xorAll(make(64, 16, -9223372036854775808), 64) == 12, "xorAll(make(64, 16, -9223372036854775808), 64)");
    assert(sumOfParts(make(64, 16, -9223372036854775808), 64) == 66, "sumOfParts(make(64, 16, -9223372036854775808), 64)");
    assert(whole(make(64, 16, -9223372036854775808), 64) == 64000522, "whole(make(64, 16, -9223372036854775808), 64)");
    assert(xorAll(make(67, 65, -9223372036854775808), 67) == -15, "xorAll(make(67, 65, -9223372036854775808), 67)");
    assert(sumOfParts(make(67, 65, -9223372036854775808), 67) == 72, "sumOfParts(make(67, 65, -9223372036854775808), 67)");
    assert(whole(make(67, 65, -9223372036854775808), 67) == 67000239, "whole(make(67, 65, -9223372036854775808), 67)");
    assert(xorAll(make(5, 1, -9223372036854775808), 5) == 1, "xorAll(make(5, 1, -9223372036854775808), 5)");
    assert(sumOfParts(make(5, 1, -9223372036854775808), 5) == -16, "sumOfParts(make(5, 1, -9223372036854775808), 5)");
    assert(whole(make(5, 1, -9223372036854775808), 5) == 5000006, "whole(make(5, 1, -9223372036854775808), 5)");
    assert(xorAll(make(64, 21, 1.5e300), 64) == -12, "xorAll(make(64, 21, 1.5e300), 64)");
    assert(sumOfParts(make(64, 21, 1.5e300), 64) == 132, "sumOfParts(make(64, 21, 1.5e300), 64)");
    assert(whole(make(64, 21, 1.5e300), 64) == 64000663, "whole(make(64, 21, 1.5e300), 64)");
    assert(xorAll(make(67, 66, 1.5e300), 67) == 14, "xorAll(make(67, 66, 1.5e300), 67)");
    assert(sumOfParts(make(67, 66, 1.5e300), 67) == 168, "sumOfParts(make(67, 66, 1.5e300), 67)");
    assert(whole(make(67, 66, 1.5e300), 67) == 67000971, "whole(make(67, 66, 1.5e300), 67)");
    assert(xorAll(make(5, 2, 1.5e300), 5) == -3, "xorAll(make(5, 2, 1.5e300), 5)");
    assert(sumOfParts(make(5, 2, 1.5e300), 5) == -58, "sumOfParts(make(5, 2, 1.5e300), 5)");
    assert(whole(make(5, 2, 1.5e300), 5) == 4999996, "whole(make(5, 2, 1.5e300), 5)");
    assert(xorAll(make(64, 26, (0 / zero)), 64) == 12, "xorAll(make(64, 26, (0 / zero)), 64)");
    assert(sumOfParts(make(64, 26, (0 / zero)), 64) == 60, "sumOfParts(make(64, 26, (0 / zero)), 64)");
    assert(whole(make(64, 26, (0 / zero)), 64) == 64000452, "whole(make(64, 26, (0 / zero)), 64)");
    assert(xorAll(make(67, 64, (0 / zero)), 67) == -12, "xorAll(make(67, 64, (0 / zero)), 67)");
    assert(sumOfParts(make(67, 64, (0 / zero)), 67) == 114, "sumOfParts(make(67, 64, (0 / zero)), 67)");
    assert(whole(make(67, 64, (0 / zero)), 67) == 67000569, "whole(make(67, 64, (0 / zero)), 67)");
    assert(xorAll(make(5, 3, (0 / zero)), 5) == -8, "xorAll(make(5, 3, (0 / zero)), 5)");
    assert(sumOfParts(make(5, 3, (0 / zero)), 5) == -100, "sumOfParts(make(5, 3, (0 / zero)), 5)");
    assert(whole(make(5, 3, (0 / zero)), 5) == 4999974, "whole(make(5, 3, (0 / zero)), 5)");
    assert(xorAll(make(64, 31, (1 / zero)), 64) == 11, "xorAll(make(64, 31, (1 / zero)), 64)");
    assert(sumOfParts(make(64, 31, (1 / zero)), 64) == 126, "sumOfParts(make(64, 31, (1 / zero)), 64)");
    assert(whole(make(64, 31, (1 / zero)), 64) == 64000641, "whole(make(64, 31, (1 / zero)), 64)");
    assert(xorAll(make(67, 65, (1 / zero)), 67) == -15, "xorAll(make(67, 65, (1 / zero)), 67)");
    assert(sumOfParts(make(67, 65, (1 / zero)), 67) == 72, "sumOfParts(make(67, 65, (1 / zero)), 67)");
    assert(whole(make(67, 65, (1 / zero)), 67) == 67000239, "whole(make(67, 65, (1 / zero)), 67)");
    assert(xorAll(make(5, 4, (1 / zero)), 5) == 3, "xorAll(make(5, 4, (1 / zero)), 5)");
    assert(sumOfParts(make(5, 4, (1 / zero)), 5) == -4, "sumOfParts(make(5, 4, (1 / zero)), 5)");
    assert(whole(make(5, 4, (1 / zero)), 5) == 5000022, "whole(make(5, 4, (1 / zero)), 5)");
    assert(xorAll(make(64, 36, (-1 / zero)), 64) == 3, "xorAll(make(64, 36, (-1 / zero)), 64)");
    assert(sumOfParts(make(64, 36, (-1 / zero)), 64) == 54, "sumOfParts(make(64, 36, (-1 / zero)), 64)");
    assert(whole(make(64, 36, (-1 / zero)), 64) == 64000345, "whole(make(64, 36, (-1 / zero)), 64)");
    assert(xorAll(make(67, 66, (-1 / zero)), 67) == 14, "xorAll(make(67, 66, (-1 / zero)), 67)");
    assert(sumOfParts(make(67, 66, (-1 / zero)), 67) == 168, "sumOfParts(make(67, 66, (-1 / zero)), 67)");
    assert(whole(make(67, 66, (-1 / zero)), 67) == 67000971, "whole(make(67, 66, (-1 / zero)), 67)");
    assert(xorAll(make(5, 0, (-1 / zero)), 5) == 7, "xorAll(make(5, 0, (-1 / zero)), 5)");
    assert(sumOfParts(make(5, 0, (-1 / zero)), 5) == 26, "sumOfParts(make(5, 0, (-1 / zero)), 5)");
    assert(whole(make(5, 0, (-1 / zero)), 5) == 5000010, "whole(make(5, 0, (-1 / zero)), 5)");
    assert(xorAll(make(64, 41, -0.25), 64) == 11, "xorAll(make(64, 41, -0.25), 64)");
    assert(sumOfParts(make(64, 41, -0.25), 64) == 118, "sumOfParts(make(64, 41, -0.25), 64)");
    assert(whole(make(64, 41, -0.25), 64) == 64000641, "whole(make(64, 41, -0.25), 64)");
    assert(xorAll(make(67, 64, -0.25), 67) == -12, "xorAll(make(67, 64, -0.25), 67)");
    assert(sumOfParts(make(67, 64, -0.25), 67) == 112, "sumOfParts(make(67, 64, -0.25), 67)");
    assert(whole(make(67, 64, -0.25), 67) == 67000569, "whole(make(67, 64, -0.25), 67)");
    assert(xorAll(make(5, 1, -0.25), 5) == 1, "xorAll(make(5, 1, -0.25), 5)");
    assert(sumOfParts(make(5, 1, -0.25), 5) == -18, "sumOfParts(make(5, 1, -0.25), 5)");
    assert(whole(make(5, 1, -0.25), 5) == 5000006, "whole(make(5, 1, -0.25), 5)");
    assert(xorAll(make(64, 46, 1e-300), 64) == -13, "xorAll(make(64, 46, 1e-300), 64)");
    assert(sumOfParts(make(64, 46, 1e-300), 64) == 186, "sumOfParts(make(64, 46, 1e-300), 64)");
    assert(whole(make(64, 46, 1e-300), 64) == 64001017, "whole(make(64, 46, 1e-300), 64)");
    assert(xorAll(make(67, 65, 1e-300), 67) == -15, "xorAll(make(67, 65, 1e-300), 67)");
    assert(sumOfParts(make(67, 65, 1e-300), 67) == 72, "sumOfParts(make(67, 65, 1e-300), 67)");
    assert(whole(make(67, 65, 1e-300), 67) == 67000239, "whole(make(67, 65, 1e-300), 67)");
    assert(xorAll(make(5, 2, 1e-300), 5) == -3, "xorAll(make(5, 2, 1e-300), 5)");
    assert(sumOfParts(make(5, 2, 1e-300), 5) == -58, "sumOfParts(make(5, 2, 1e-300), 5)");
    assert(whole(make(5, 2, 1e-300), 5) == 4999996, "whole(make(5, 2, 1e-300), 5)");
    assert(byTen(0) == 0, "byTen(0)");
    assert(byMinusThree(0) == 0, "byMinusThree(0)");
    assert(byTwo(0) == 0, "byTwo(0)");
    assert(byMinusOne(0) == 0, "byMinusOne(0)");
    assert(byLarge(0) == 0, "byLarge(0)");
    assert(wideByThree(0) == 1431655765, "wideByThree(0)");
    assert(byTen(1) == 0, "byTen(1)");
    assert(byMinusThree(1) == 0, "byMinusThree(1)");
    assert(byTwo(1) == 0, "byTwo(1)");
    assert(byMinusOne(1) == -1, "byMinusOne(1)");
    assert(byLarge(1) == 0, "byLarge(1)");
    assert(wideByThree(1) == 1431655765, "wideByThree(1)");
    assert(byTen(-1) == 0, "byTen(-1)");
    assert(byMinusThree(-1) == 0, "byMinusThree(-1)");
    assert(byTwo(-1) == 0, "byTwo(-1)");
    assert(byMinusOne(-1) == 1, "byMinusOne(-1)");
    assert(byLarge(-1) == 0, "byLarge(-1)");
    assert(wideByThree(-1) == 1431655765, "wideByThree(-1)");
    assert(byTen(2) == 0, "byTen(2)");
    assert(byMinusThree(2) == 0, "byMinusThree(2)");
    assert(byTwo(2) == 1, "byTwo(2)");
    assert(byMinusOne(2) == -2, "byMinusOne(2)");
    assert(byLarge(2) == 0, "byLarge(2)");
    assert(wideByThree(2) == 1431655766, "wideByThree(2)");
    assert(byTen(-2) == 0, "byTen(-2)");
    assert(byMinusThree(-2) == 0, "byMinusThree(-2)");
    assert(byTwo(-2) == -1, "byTwo(-2)");
    assert(byMinusOne(-2) == 2, "byMinusOne(-2)");
    assert(byLarge(-2) == 0, "byLarge(-2)");
    assert(wideByThree(-2) == 1431655764, "wideByThree(-2)");
    assert(byTen(3) == 0, "byTen(3)");
    assert(byMinusThree(3) == -1, "byMinusThree(3)");
    assert(byTwo(3) == 1, "byTwo(3)");
    assert(byMinusOne(3) == -3, "byMinusOne(3)");
    assert(byLarge(3) == 0, "byLarge(3)");
    assert(wideByThree(3) == 1431655766, "wideByThree(3)");
    assert(byTen(-3) == 0, "byTen(-3)");
    assert(byMinusThree(-3) == 1, "byMinusThree(-3)");
    assert(byTwo(-3) == -1, "byTwo(-3)");
    assert(byMinusOne(-3) == 3, "byMinusOne(-3)");
    assert(byLarge(-3) == 0, "byLarge(-3)");
    assert(wideByThree(-3) == 1431655764, "wideByThree(-3)");
    assert(byTen(9) == 0, "byTen(9)");
    assert(byMinusThree(9) == -3, "byMinusThree(9)");
    assert(byTwo(9) == 4, "byTwo(9)");
    assert(byMinusOne(9) == -9, "byMinusOne(9)");
    assert(byLarge(9) == 0, "byLarge(9)");
    assert(wideByThree(9) == 1431655768, "wideByThree(9)");
    assert(byTen(10) == 1, "byTen(10)");
    assert(byMinusThree(10) == -3, "byMinusThree(10)");
    assert(byTwo(10) == 5, "byTwo(10)");
    assert(byMinusOne(10) == -10, "byMinusOne(10)");
    assert(byLarge(10) == 0, "byLarge(10)");
    assert(wideByThree(10) == 1431655768, "wideByThree(10)");
    assert(byTen(-9) == 0, "byTen(-9)");
    assert(byMinusThree(-9) == 3, "byMinusThree(-9)");
    assert(byTwo(-9) == -4, "byTwo(-9)");
    assert(byMinusOne(-9) == 9, "byMinusOne(-9)");
    assert(byLarge(-9) == 0, "byLarge(-9)");
    assert(wideByThree(-9) == 1431655762, "wideByThree(-9)");
    assert(byTen(-10) == -1, "byTen(-10)");
    assert(byMinusThree(-10) == 3, "byMinusThree(-10)");
    assert(byTwo(-10) == -5, "byTwo(-10)");
    assert(byMinusOne(-10) == 10, "byMinusOne(-10)");
    assert(byLarge(-10) == 0, "byLarge(-10)");
    assert(wideByThree(-10) == 1431655762, "wideByThree(-10)");
    assert(byTen(11) == 1, "byTen(11)");
    assert(byMinusThree(11) == -3, "byMinusThree(11)");
    assert(byTwo(11) == 5, "byTwo(11)");
    assert(byMinusOne(11) == -11, "byMinusOne(11)");
    assert(byLarge(11) == 0, "byLarge(11)");
    assert(wideByThree(11) == 1431655769, "wideByThree(11)");
    assert(byTen(19) == 1, "byTen(19)");
    assert(byMinusThree(19) == -6, "byMinusThree(19)");
    assert(byTwo(19) == 9, "byTwo(19)");
    assert(byMinusOne(19) == -19, "byMinusOne(19)");
    assert(byLarge(19) == 0, "byLarge(19)");
    assert(wideByThree(19) == 1431655771, "wideByThree(19)");
    assert(byTen(20) == 2, "byTen(20)");
    assert(byMinusThree(20) == -6, "byMinusThree(20)");
    assert(byTwo(20) == 10, "byTwo(20)");
    assert(byMinusOne(20) == -20, "byMinusOne(20)");
    assert(byLarge(20) == 0, "byLarge(20)");
    assert(wideByThree(20) == 1431655772, "wideByThree(20)");
    assert(byTen(29) == 2, "byTen(29)");
    assert(byMinusThree(29) == -9, "byMinusThree(29)");
    assert(byTwo(29) == 14, "byTwo(29)");
    assert(byMinusOne(29) == -29, "byMinusOne(29)");
    assert(byLarge(29) == 0, "byLarge(29)");
    assert(wideByThree(29) == 1431655775, "wideByThree(29)");
    assert(byTen(123456789) == 12345678, "byTen(123456789)");
    assert(byMinusThree(123456789) == -41152263, "byMinusThree(123456789)");
    assert(byTwo(123456789) == 61728394, "byTwo(123456789)");
    assert(byMinusOne(123456789) == -123456789, "byMinusOne(123456789)");
    assert(byLarge(123456789) == 0, "byLarge(123456789)");
    assert(wideByThree(123456789) == 1472808028, "wideByThree(123456789)");
    assert(byTen(-123456789) == -12345678, "byTen(-123456789)");
    assert(byMinusThree(-123456789) == 41152263, "byMinusThree(-123456789)");
    assert(byTwo(-123456789) == -61728394, "byTwo(-123456789)");
    assert(byMinusOne(-123456789) == 123456789, "byMinusOne(-123456789)");
    assert(byLarge(-123456789) == 0, "byLarge(-123456789)");
    assert(wideByThree(-123456789) == 1390503502, "wideByThree(-123456789)");
    assert(byTen(2147483647) == 214748364, "byTen(2147483647)");
    assert(byMinusThree(2147483647) == -715827882, "byMinusThree(2147483647)");
    assert(byTwo(2147483647) == 1073741823, "byTwo(2147483647)");
    assert(byMinusOne(2147483647) == -2147483647, "byMinusOne(2147483647)");
    assert(byLarge(2147483647) == 2, "byLarge(2147483647)");
    assert(wideByThree(2147483647) == 2147483647, "wideByThree(2147483647)");
    assert(byTen(-2147483647) == -214748364, "byTen(-2147483647)");
    assert(byMinusThree(-2147483647) == 715827882, "byMinusThree(-2147483647)");
    assert(byTwo(-2147483647) == -1073741823, "byTwo(-2147483647)");
    assert(byMinusOne(-2147483647) == 2147483647, "byMinusOne(-2147483647)");
    assert(byLarge(-2147483647) == -2, "byLarge(-2147483647)");
    assert(wideByThree(-2147483647) == 715827883, "wideByThree(-2147483647)");
    assert(byTen(-2147483648) == -214748364, "byTen(-2147483648)");
    assert(byMinusThree(-2147483648) == 715827882, "byMinusThree(-2147483648)");
    assert(byTwo(-2147483648) == -1073741824, "byTwo(-2147483648)");
    assert(byMinusOne(-2147483648) == -2147483648, "byMinusOne(-2147483648)");
    assert(byLarge(-2147483648) == -2, "byLarge(-2147483648)");
    assert(wideByThree(-2147483648) == 715827882, "wideByThree(-2147483648)");
    assert(byTen(1000000006) == 100000000, "byTen(1000000006)");
    assert(byMinusThree(1000000006) == -333333335, "byMinusThree(1000000006)");
    assert(byTwo(1000000006) == 500000003, "byTwo(1000000006)");
    assert(byMinusOne(1000000006) == -1000000006, "byMinusOne(1000000006)");
    assert(byLarge(1000000006) == 0, "byLarge(1000000006)");
    assert(wideByThree(1000000006) == 1764989100, "wideByThree(1000000006)");
    assert(byTen(1000000007) == 100000000, "byTen(1000000007)");
    assert(byMinusThree(1000000007) == -333333335, "byMinusThree(1000000007)");
    assert(byTwo(1000000007) == 500000003, "byTwo(1000000007)");
    assert(byMinusOne(1000000007) == -1000000007, "byMinusOne(1000000007)");
    assert(byLarge(1000000007) == 1, "byLarge(1000000007)");
    assert(wideByThree(1000000007) == 1764989101, "wideByThree(1000000007)");
    assert(byTen(2000000014) == 200000001, "byTen(2000000014)");
    assert(byMinusThree(2000000014) == -666666671, "byMinusThree(2000000014)");
    assert(byTwo(2000000014) == 1000000007, "byTwo(2000000014)");
    assert(byMinusOne(2000000014) == -2000000014, "byMinusOne(2000000014)");
    assert(byLarge(2000000014) == 2, "byLarge(2000000014)");
    assert(wideByThree(2000000014) == 2098322436, "wideByThree(2000000014)");
    assert(middle(make(0, -1, 0), 0) == 0, "middle(make(0, -1, 0), 0)");
    assert(middle(make(0, -1, 0), 1) == 0, "middle(make(0, -1, 0), 1)");
    assert(middle(make(0, -1, 0), 7) == 3, "middle(make(0, -1, 0), 7)");
    assert(middle(make(0, -1, 0), -3) == -1, "middle(make(0, -1, 0), -3)");
    assert(middle(make(0, -1, 0), 2147483647) == 1073741823, "middle(make(0, -1, 0), 2147483647)");
    assert(middle(make(0, -1, 0), -2147483648) == -1073741824, "middle(make(0, -1, 0), -2147483648)");
    assert(middle(make(1, -1, 0), 0) == 0, "middle(make(1, -1, 0), 0)");
    assert(middle(make(1, -1, 0), 1) == 1, "middle(make(1, -1, 0), 1)");
    assert(middle(make(1, -1, 0), 7) == 4, "middle(make(1, -1, 0), 7)");
    assert(middle(make(1, -1, 0), -3) == -1, "middle(make(1, -1, 0), -3)");
    assert(middle(make(1, -1, 0), 2147483647) == 1073741824, "middle(make(1, -1, 0), 2147483647)");
    assert(middle(make(1, -1, 0), -2147483648) == -1073741823, "middle(make(1, -1, 0), -2147483648)");
    assert(middle(make(2, -1, 0), 0) == 1, "middle(make(2, -1, 0), 0)");
    assert(middle(make(2, -1, 0), 1) == 1, "middle(make(2, -1, 0), 1)");
    assert(middle(make(2, -1, 0), 7) == 4, "middle(make(2, -1, 0), 7)");
    assert(middle(make(2, -1, 0), -3) == 0, "middle(make(2, -1, 0), -3)");
    assert(middle(make(2, -1, 0), 2147483647) == 1073741824, "middle(make(2, -1, 0), 2147483647)");
    assert(middle(make(2, -1, 0), -2147483648) == -1073741823, "middle(make(2, -1, 0), -2147483648)");
    assert(middle(make(5, -1, 0), 0) == 2, "middle(make(5, -1, 0), 0)");
    assert(middle(make(5, -1, 0), 1) == 3, "middle(make(5, -1, 0), 1)");
    assert(middle(make(5, -1, 0), 7) == 6, "middle(make(5, -1, 0), 7)");
    assert(middle(make(5, -1, 0), -3) == 1, "middle(make(5, -1, 0), -3)");
    assert(middle(make(5, -1, 0), 2147483647) == 1073741826, "middle(make(5, -1, 0), 2147483647)");
    assert(middle(make(5, -1, 0), -2147483648) == -1073741821, "middle(make(5, -1, 0), -2147483648)");
    assert(middle(make(100, -1, 0), 0) == 50, "middle(make(100, -1, 0), 0)");
    assert(middle(make(100, -1, 0), 1) == 50, "middle(make(100, -1, 0), 1)");
    assert(middle(make(100, -1, 0), 7) == 53, "middle(make(100, -1, 0), 7)");
    assert(middle(make(100, -1, 0), -3) == 48, "middle(make(100, -1, 0), -3)");
    assert(middle(make(100, -1, 0), 2147483647) == 1073741873, "middle(make(100, -1, 0), 2147483647)");
    assert(middle(make(100, -1, 0), -2147483648) == -1073741774, "middle(make(100, -1, 0), -2147483648)");
    assert(quotientsOf(0) == 0, "quotientsOf(0)");
    assert(quotientsOf(1) == 999286, "quotientsOf(1)");
    assert(quotientsOf(9) == 8969142, "quotientsOf(9)");
    assert(quotientsOf(64) == 62976946, "quotientsOf(64)");
    assert(quotientsOf(300) == 315309496, "quotientsOf(300)");
    assert(halfOfNumber(7) == 3, "halfOfNumber(7)");
    assert(halfOfNumber(-7) == -3, "halfOfNumber(-7)");
    assert(halfOfNumber(7.5) == 3, "halfOfNumber(7.5)");
    assert(halfOfNumber(-7.5) == -3, "halfOfNumber(-7.5)");
    assert(halfOfNumber(4294967297) == -2147483648, "halfOfNumber(4294967297)");
    assert(halfOfNumber(1e18) == -743309312, "halfOfNumber(1e18)");
    assert(halfOfNumber((0 / zero)) == 0, "halfOfNumber((0 / zero))");
    assert(halfOfNumber((1 / zero)) == 0, "halfOfNumber((1 / zero))");

    print("done.");
}
