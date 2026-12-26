// A loop that leaves when it finds what it looks for, counted in an s32 against an array's length: the counter is
// one of 64 bits where the length is one the s32 reaches, not a 32-bit one widened for each element (#2550).
export function firstAbove(a: number[], limit: number): int {
    for (let i = 0; i < a.length; i++) if (a[i] > limit) return i;
    return -1;
}

export function allAbove(a: number[], limit: number): boolean {
    for (let i = 0; i < a.length; i++) if (!(a[i] > limit)) return false;
    return true;
}

// from the third element, and the counter read after the loop
function firstNegativeFrom2(a: number[]): int {
    let i = 2;
    for (; i < a.length; i++) if (a[i] < 0) break;
    return i;
}

// two arrays by one counter, some elements skipped
function firstPair(a: number[], b: number[]): int {
    for (let i = 0; i < a.length; i++) {
        if (a[i] == 0) continue;
        if (a[i] == b[i]) return i;
    }
    return -1;
}

// the counter itself is what is summed
function sumUntil(a: number[], stop: number): int {
    let s = 0;
    for (let i = 0; i < a.length; i++) {
        if (a[i] == stop) break;
        s += i;
    }
    return s;
}

function main() {
    const a: number[] = [];
    for (let i = 0; i < 1000; i++) a.push(i * 0.5);
    assert(firstAbove(a, -1) == 0, "first");
    assert(firstAbove(a, 100.2) == 201, "middle");
    assert(firstAbove(a, 499) == 999, "last");
    assert(firstAbove(a, 499.5) == -1, "none");
    assert(firstAbove([], 0) == -1, "empty");
    assert(allAbove(a, -1) && !allAbove(a, 0) && !allAbove(a, 300) && allAbove([], 5), "every");

    const b: number[] = [3, -1, 4, 1, -5, 9];
    assert(firstNegativeFrom2(b) == 4, "from the third");
    assert(firstNegativeFrom2([1, -1, 2, 3]) == 4, "not found: the length");
    assert(firstNegativeFrom2([-1]) == 2, "shorter than the start");

    assert(firstPair([0, 1, 2, 3], [0, 5, 2, 3]) == 2, "pair");
    assert(firstPair([0, 0], [0, 0]) == -1, "skipped");
    assert(sumUntil(a, 5) == 45 && sumUntil(a, -3) == 499500 && sumUntil([], 1) == 0, "counter summed");

    print("done.");
}
