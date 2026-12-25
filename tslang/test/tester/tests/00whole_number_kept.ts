// A whole number kept in a `number` (#2491): made of integers, it is worked out as an integer while the doubles are
// exact, and the answers are the doubles' own.

// a hash under a mask: every step is exact
export function hashMasked(a: int[]): number {
    let h: number = 0;
    for (let i = 0; i < a.length; i++) h = (h * 31 + a[i]) & 0xffffff;
    return h;
}

// under `| 0`: negative values, a product of 47 bits
export function hashSigned(a: int[]): number {
    let h: number = 7;
    for (let i = 0; i < a.length; i++) h = (h * 65599 + a[i]) | 0;
    return h;
}

// under `>>> 0`: up to 2^32 - 1
export function hashUnsigned(a: int[]): number {
    let h: number = 5381;
    for (let i = 0; i < a.length; i++) h = ((h * 33) ^ a[i]) >>> 0;
    return h;
}

// a product past 2^53 is not exact: the double's own rounding
export function hashInexact(a: int[]): number {
    let h: number = 1;
    for (let i = 0; i < a.length; i++) h = (h * 4294967295 + a[i]) | 0;
    return h;
}

// differences, and one of two values
export function mixed(a: int[]): number {
    let h: number = 3;
    for (let i = 0; i < a.length; i++) {
        const t: number = (i & 1) == 0 ? h - a[i] * 3 : a[i] - h;
        h = (t * 5 - 1) & 0x7fffff;
    }

    return h;
}

// a `number` index against a length read each time, the array written
export function scaleByNumber(d: number[]): number {
    for (let i: number = 0; i < d.length; i++) d[i] = d[i] * 2;
    return d[d.length - 1];
}

export function sumByNumber(d: number[]): number {
    let s: number = 0;
    for (let i: number = 0; i < d.length; i++) s += d[i];
    return s;
}

// (through the last index, by two, from a fraction: the last one is no whole number)
export function sumThrough(d: number[]): number {
    let s: number = 0;
    for (let i: number = 0; i <= d.length - 1; i += 2) s += d[i];
    return s;
}

export function countByHalf(n: number): number {
    let c = 0;
    for (let i: number = 0.5; i < n; i++) c++;
    return c;
}

export function countToFraction(): number {
    let c = 0;
    for (let i: number = 0; i < 6.5; i += 2) c++;
    return c;
}

// the array grows while the loop reads its length
export function growByNumber(): number {
    const d: number[] = [1, 2, 3];
    for (let i: number = 0; i < d.length && i < 9; i++) if (d.length < 7) d.push(i);
    return d.length * 100 + d[d.length - 1];
}

// the remainder by a power of two, held against a whole constant
export function even(x: number): boolean { return x % 2 == 0; }
export function odd(x: number): boolean { return x % 2 != 0; }
export function isOne(x: number): boolean { return x % 2 == 1; }
export function isMinusOne(x: number): boolean { return x % 2 == -1; }
export function threeOfFour(x: number): boolean { return x % 4 === 3; }
export function notMinusThreeOfEight(x: number): boolean { return x % 8 != -3; }
export function byMinusTwo(x: number): boolean { return x % -2 == 0; }
export function half(x: number): boolean { return x % 2 == 0.5; }
export function outside(x: number): boolean { return x % 4 == 4; }
export function ofThree(x: number): boolean { return x % 3 == 0; }

function remainders(xs: number[]): number {
    let bits: number = 0;
    for (let i = 0; i < xs.length; i++) {
        const x = xs[i];
        let b = 0;
        if (even(x)) b |= 1;
        if (odd(x)) b |= 2;
        if (isOne(x)) b |= 4;
        if (isMinusOne(x)) b |= 8;
        if (threeOfFour(x)) b |= 16;
        if (notMinusThreeOfEight(x)) b |= 32;
        if (byMinusTwo(x)) b |= 64;
        if (half(x)) b |= 128;
        if (outside(x)) b |= 256;
        if (ofThree(x)) b |= 512;
        bits = (bits * 7 + b) % 1000000007;
    }

    return bits;
}

export function countEven(a: number[]): number {
    let c: number = 0;
    for (let i = 0; i < a.length; i++) if (a[i] % 2 == 0) c++;
    return c;
}

function values(): number[] {
    const a: int[] = [];
    const n: number[] = [];
    for (let i = 0; i < 300; i++) {
        a.push((i * 7919) % 10007);
        n.push((i * 7919) % 10007);
    }

    const big: number = 9007199254740992;
    const zero: number = 0;
    const xs: number[] = [0, -zero, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 7, -7, 8, -8, 11, -11, 13, -13, 0.5, -0.5, 1.5, -1.5, 2.5, 3.5, -3.5,
        4294967296, 4294967295, -4294967295, 2147483647, -2147483648, 2147483649, big, big - 1, -big, big + 2, big * 2, -big * 4,
        big * 1024, -big * 1024, big * 2048, 1e300, -1e300, 1e-300, zero / zero, 1 / zero, -1 / zero];
    const d: number[] = [];
    for (let i = 0; i < 41; i++) d.push(i + 0.25);
    const r: number[] = [];
    r.push(hashMasked(a));
    r.push(hashSigned(a));
    r.push(hashUnsigned(a));
    r.push(hashInexact(a));
    r.push(mixed(a));
    r.push(scaleByNumber(d));
    r.push(d[0] + d[7] + d.length);
    r.push(sumByNumber(d));
    r.push(sumThrough(d));
    r.push(sumThrough([]));
    r.push(countByHalf(5));
    r.push(countByHalf(4.5));
    r.push(countToFraction());
    r.push(growByNumber());
    r.push(remainders(xs));
    r.push(countEven(n));
    r.push(countEven(xs));
    return r;
}

// the remainder tests of numbers that are no 32-bit whole numbers (#2498): the short way is not theirs
export function remainderBits(x: number): number {
    let b = 0;
    if (x % 2 == 0) b += 1;
    if (x % 2 == 1) b += 2;
    if (x % 2 == -1) b += 4;
    if (x % 4 == 0) b += 8;
    if (x % 8 == 3) b += 16;
    if (x % 8 == -5) b += 32;
    if (x % 2147483648 == 0) b += 64;
    if (x % 2 != 0) b += 128;
    if (x % 16 != -15) b += 256;
    return b;
}
function main() {
    const edges: number[] = [0, -0, 1, -1, 2, -2, 3, -3, 4, -5, 11, -15, 0.5, -0.5, 2.5, 2147483647, 2147483648, -2147483648, -2147483649, 2147483650, 4294967296, 4294967299, -4294967301, 3000000000, 9007199254740992, 9007199254740991, -9007199254740991, 1e300, -1e300, 9223372036854775808, 18446744073709551616, 5e-324, NaN, Infinity, -Infinity];
    let tested = "";
    for (let i = 0; i < edges.length; i++) tested += remainderBits(edges[i]) + ",";
    // (Node's answer)
    assert(tested == "329,329,386,388,257,257,402,388,265,420,402,132,384,384,384,386,329,329,388,257,329,402,420,265,329,386,132,329,329,329,329,384,384,384,384,", "remainder tests at the edges");
    // (Node's answers)
    const expected: number[] = [3155120, -1501560585, 3680874815, 7025, 4559951, 80.5, 56, 1660.5, 850.5, 0, 5, 4, 4, 703, 180001147, 150, 20];
    const r = values();
    assert(r.length == expected.length, "as many values");
    for (let i = 0; i < expected.length; i++) {
        if (r[i] != expected[i]) print("value", i, r[i], expected[i]);
        assert(r[i] == expected[i], "a whole number kept in a number");
    }

    print("done.");
}
