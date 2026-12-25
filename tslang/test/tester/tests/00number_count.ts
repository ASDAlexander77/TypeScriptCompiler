// A count kept in a `number` (#2495): `let c: number = 0; ... c++`. It has no bound in a test of its own, but one in
// how many times its sums can run: the passes of the loops they are in. Where those are known and the count stays
// inside 2^53, it is counted in an integer. A loop that ends by an `int` counter is left within 2^32 passes or never,
// which bounds a count that is read only after it. Any other count stays a double, with a double's rounding.

export function countEven(a: number[]): number {
    let c: number = 0;
    for (let r = 0; r < 300; r++)
        for (let i = 0; i < a.length; i++)
            if (a[i] % 2 == 0) c++;
    return c;
}

export function lengths(a: number[][]): number {
    let c: number = 0;
    for (let i = 0; i < a.length; i++) c += a[i].length;
    return c;
}

export function halvings(n: int): number {
    let c: number = 0, k = n;
    while (k > 1) { k = k >> 1; c++; }
    return c;
}

export function upDown(a: number[]): number {
    let c: number = 100;
    for (let i = 0; i < a.length; i++) { if (a[i] > 3) c--; else c++; }
    return c;
}

export function upDownByTwo(a: number[]): number {
    let c: number = 100;
    for (let i = 0; i < 2000; i++) { if (a[i] > 3) c -= 2; else c += 1; }
    return c;
}

// a count that starts again, and the most it was (read in its loop: a double)
export function longestRun(a: number[]): number {
    let run: number = 0, most: number = 0;
    for (let i = 0; i < a.length; i++) {
        if (a[i] > 2) run++; else run = 0;
        if (run > most) most = run;
    }

    return most;
}

// a count tested in its loop, and read as an index
export function firstTen(a: number[]): number {
    let c: number = 0, t: number = 0;
    for (let i = 0; i < a.length; i++) {
        if (c < 10 && a[i] > 3) { t += a[c]; c++; }
    }

    return t * 100 + c;
}

// at 2^53 a double that goes up by one stays where it is: not a count in integers
export function pastExact(n: int, from: number): number {
    let c: number = from;
    for (let i = 0; i < n; i++) c++;
    return c;
}

export function pastExactDown(a: number[]): number {
    let c: number = -9007199254740990;
    for (let i = 0; i < a.length; i++) c--;
    for (let i = 0; i < 3; i++) c++;
    return c;
}

// by two a double goes on past 2^53: not a count in integers
export function pastExactByTwo(a: number[]): number {
    let c: number = 9007199254740986;
    for (let i = 0; i < a.length; i++) c += 2;
    return c;
}

export function sumOfLengths(a: number[]): number {
    let c: number = 0;
    for (let i = 0; i < 1000; i++) c += a.length;
    return c;
}

export function bigSteps(n: int): number {
    let c: number = 0;
    for (let i = 0; i < n; i++) c += 4294967296;
    return c;
}

export function byHalves(n: int): number {
    let c: number = 0;
    for (let i = 0; i < n; i++) c += 0.5;
    return c;
}

export function fromNaN(n: int, first: number): number {
    let c: number = first;
    for (let i = 0; i < n; i++) c++;
    return c;
}

export function text(a: number[]): string {
    let c: number = 0;
    for (let i = 0; i < a.length; i++) if (a[i] != 1) c++;
    return `${c}`;
}

function numbers(): number[] {
    const a: number[] = [];
    for (let i = 0; i < 2000; i++) a.push(i * 3 % 7);
    return a;
}

function main() {
    const a = numbers();
    const r: number[] = [];
    r.push(countEven(a));
    r.push(lengths([numbers(), numbers(), [1, 2], []]));
    r.push(halvings(1000));
    r.push(halvings(0));
    r.push(upDown(a));
    r.push(upDownByTwo(a));
    r.push(longestRun(a));
    r.push(firstTen(a));
    r.push(pastExact(5, 9007199254740990));
    r.push(pastExact(5, 9007199254740992));
    r.push(pastExactDown([1, 2, 3, 4, 5]));
    r.push(pastExactByTwo([1, 2, 3, 4, 5]));
    r.push(sumOfLengths(a));
    r.push(bigSteps(3000000));
    r.push(byHalves(7));
    r.push(fromNaN(4, 0.25));
    // (Node's answers)
    const expected: number[] = [342900, 4002, 9, 0, 386, -471, 2, 3010, 9007199254740992, 9007199254740992, -9007199254740989, 9007199254740996, 2000000, 12884901888000000, 3.5, 4.25];
    assert(r.length == expected.length, "as many values");
    for (let i = 0; i < expected.length; i++) {
        if (r[i] != expected[i]) print("value", i, r[i], expected[i]);
        assert(r[i] == expected[i], "a count kept in a number");
    }

    const none = fromNaN(3, NaN);
    assert(none != none, "a count from NaN is NaN");
    assert(fromNaN(3, Infinity) == Infinity, "a count from infinity");
    assert(text(a) == "1715", "a count as text");
    print("done.");
}
