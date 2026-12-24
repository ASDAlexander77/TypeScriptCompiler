// `%` of two numbers is an integer's remainder where both are whole numbers of 32 bits, and fmod's for the rest (#2447):
// the same value, to the sign of a zero.
declare function fmod(x: number, y: number): number;

const inf: number = 1 / 0;
const nan: number = 0 / 0;
const values: number[] = [
    0, -0, 1, -1, 2, -2, 3, 7, -7, 10, 0.5, -0.5, 2.5, -2.5, 7.25, 1e-300, -1e-300, 1e300, 2147483647, 2147483648, 2147483649, -2147483647,
    -2147483648, -2147483649, 4294967295, 4294967296, 4294967297, -4294967296, 9007199254740991, 9223372036854775807, -9223372036854775808,
    1e19, inf, -inf, nan
];

// the same number: a NaN is one, -0 is not 0
function same(a: number, b: number): boolean {
    return a != a ? b != b : a == b && (a != 0 || 1 / a == 1 / b);
}

function check(got: number, x: number, y: number) {
    const expected = fmod(x, y);
    if (!same(got, expected)) print(x, y, got, expected);
    assert(same(got, expected), "the remainder is fmod's");
}

function whole(a: number[], i: int): number { return a[i] % 2; }
function isEven(x: number): boolean { return x % 2 == 0; }
function ofInt(i: int, y: number): number { const x: number = i; return x % y; }
function slot(x: number): int { return <int>(x % 10); }

// nearly each number is less than the divisor (#2464)
function wrapped(n: int): number { let t: number = 0; for (let i = 1; i < n; i++) t = (t + i % 7) % 103; return t; }

function main() {
    assert(wrapped(1000) == 10);
    for (let i = 0; i < values.length; i++) {
        const x = values[i];
        for (let j = 0; j < values.length; j++) check(x % values[j], x, values[j]);
        // divisors known when compiling
        check(x % 1, x, 1);
        check(x % -1, x, -1);
        check(x % 7, x, 7);
        check(x % -7, x, -7);
        check(x % 2147483647, x, 2147483647);
        check(x % 2147483648, x, 2147483648);
        check(x % 0, x, 0);
        check(x % 0.5, x, 0.5);
        check(x % inf, x, inf);
        check(whole(values, i), x, 2);
        assert(isEven(x) == (fmod(x, 2) == 0));
    }

    for (let i = -50; i <= 50; i++) {
        for (let j = -12; j <= 12; j++) check(ofInt(i, j), i, j);
        const x: number = i;
        assert(slot(x) == <int>fmod(x, 10));
    }

    let sum: number = 0;
    for (let i: number = 1; i < 1000; i++) sum += i % 7;
    assert(sum == 2997);
    print("done.");
}

main();
