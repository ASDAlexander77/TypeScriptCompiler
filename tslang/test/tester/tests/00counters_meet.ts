// Two counters that go toward each other, `for (let i = 0, j = a.length - 1; i < j; i++, j--)` (#2524): the loop
// gets a copy in which both are s32 between their starts, with no check of either (CountersMeetPass), and - over a
// number[] - with no growth (ArrayGrowVersioningPass). quick-shapes-ir.cmake reads the IR; main holds every form
// against what Node gives: lengths from 0, both parities, parts of an array, counters that never meet, a counter
// that starts past the end.

export function reverse(a: number[]): void {
    for (let i = 0, j = a.length - 1; i < j; i++, j--) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

export function reverseBetween(a: number[], from: int, to: int): void {
    for (let i = from, j = to; i < j; i++, j--) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

export function reverseWhile(a: number[]): void {
    let i = 0;
    let j = a.length - 1;
    while (i < j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
    }
}

// reads only
export function sameBothWays(a: number[]): boolean {
    for (let i = 0, j = a.length - 1; i < j; i++, j--) {
        if (a[i] != a[j]) return false;
    }

    return true;
}

export function endsSum(a: number[]): number {
    let s: number = 0;
    for (let i = 0, j = a.length - 1; i < j; i++, j--) s += a[i] * a[j];
    return s;
}

// j starts one past the end: the array grows by the first store
export function fromEnds(a: number[], past: int): void {
    for (let i = 0, j = a.length - 1 + past; i < j; i++, j--) {
        a[j] = i;
        a[i] = j;
    }
}

function make(n: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(((i * 7) % 23) * 0.25 - 2);
    return a;
}

function mirrored(n: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i < n - 1 - i ? i : n - 1 - i);
    return a;
}

// what a holds, and how long it is
function sig(a: number[]): number {
    let s: number = a.length * 1000000;
    for (let i = 0; i < a.length; i++) s += a[i] * (i + 1);
    return s;
}

function reversed(a: number[]): number { reverse(a); return sig(a); }
function reversedBetween(a: number[], from: int, to: int): number { reverseBetween(a, from, to); return sig(a); }
function reversedWhile(a: number[]): number { reverseWhile(a); return sig(a); }
function filledFromEnds(a: number[], past: int): number { fromEnds(a, past); return sig(a); }

function main() {
    assert(reversed(make(0)) == 0, "reversed(make(0))");
    assert(reversedWhile(make(0)) == 0, "reversedWhile(make(0))");
    assert(endsSum(make(0)) == 0, "endsSum(make(0))");
    assert(sameBothWays(make(0)) ? 1 : 0 == 1, "sameBothWays(make(0)) ? 1 : 0");
    assert(sameBothWays(mirrored(0)) ? 1 : 0 == 1, "sameBothWays(mirrored(0)) ? 1 : 0");
    assert(filledFromEnds(make(0), 0) == 0, "filledFromEnds(make(0), 0)");
    assert(filledFromEnds(make(0), 1) == 0, "filledFromEnds(make(0), 1)");
    assert(reversed(make(1)) == 999998, "reversed(make(1))");
    assert(reversedWhile(make(1)) == 999998, "reversedWhile(make(1))");
    assert(endsSum(make(1)) == 0, "endsSum(make(1))");
    assert(sameBothWays(make(1)) ? 1 : 0 == 1, "sameBothWays(make(1)) ? 1 : 0");
    assert(sameBothWays(mirrored(1)) ? 1 : 0 == 1, "sameBothWays(mirrored(1)) ? 1 : 0");
    assert(filledFromEnds(make(1), 0) == 999998, "filledFromEnds(make(1), 0)");
    assert(filledFromEnds(make(1), 1) == 2000001, "filledFromEnds(make(1), 1)");
    assert(reversed(make(2)) == 1999995.75, "reversed(make(2))");
    assert(reversedWhile(make(2)) == 1999995.75, "reversedWhile(make(2))");
    assert(endsSum(make(2)) == 0.5, "endsSum(make(2))");
    assert(sameBothWays(make(2)) ? 1 : 0 == 0, "sameBothWays(make(2)) ? 1 : 0");
    assert(sameBothWays(mirrored(2)) ? 1 : 0 == 1, "sameBothWays(mirrored(2)) ? 1 : 0");
    assert(filledFromEnds(make(2), 0) == 2000001, "filledFromEnds(make(2), 0)");
    assert(filledFromEnds(make(2), 1) == 3000001.5, "filledFromEnds(make(2), 1)");
    assert(reversed(make(3)) == 2999995, "reversed(make(3))");
    assert(reversedWhile(make(3)) == 2999995, "reversedWhile(make(3))");
    assert(endsSum(make(3)) == -3, "endsSum(make(3))");
    assert(sameBothWays(make(3)) ? 1 : 0 == 0, "sameBothWays(make(3)) ? 1 : 0");
    assert(sameBothWays(mirrored(3)) ? 1 : 0 == 1, "sameBothWays(mirrored(3)) ? 1 : 0");
    assert(filledFromEnds(make(3), 0) == 3000001.5, "filledFromEnds(make(3), 0)");
    assert(filledFromEnds(make(3), 1) == 4000010, "filledFromEnds(make(3), 1)");
    assert(reversed(make(4)) == 3999997.5, "reversed(make(4))");
    assert(reversedWhile(make(4)) == 3999997.5, "reversedWhile(make(4))");
    assert(endsSum(make(4)) == -6.875, "endsSum(make(4))");
    assert(sameBothWays(make(4)) ? 1 : 0 == 0, "sameBothWays(make(4)) ? 1 : 0");
    assert(sameBothWays(mirrored(4)) ? 1 : 0 == 1, "sameBothWays(mirrored(4)) ? 1 : 0");
    assert(filledFromEnds(make(4), 0) == 4000010, "filledFromEnds(make(4), 0)");
    assert(filledFromEnds(make(4), 1) == 5000018.5, "filledFromEnds(make(4), 1)");
    assert(reversed(make(5)) == 4999999.25, "reversed(make(5))");
    assert(reversedWhile(make(5)) == 4999999.25, "reversedWhile(make(5))");
    assert(endsSum(make(5)) == 0.6875, "endsSum(make(5))");
    assert(sameBothWays(make(5)) ? 1 : 0 == 0, "sameBothWays(make(5)) ? 1 : 0");
    assert(sameBothWays(mirrored(5)) ? 1 : 0 == 1, "sameBothWays(mirrored(5)) ? 1 : 0");
    assert(filledFromEnds(make(5), 0) == 5000018.5, "filledFromEnds(make(5), 0)");
    assert(filledFromEnds(make(5), 1) == 6000035, "filledFromEnds(make(5), 1)");
    assert(reversed(make(8)) == 8000011.75, "reversed(make(8))");
    assert(reversedWhile(make(8)) == 8000011.75, "reversedWhile(make(8))");
    assert(endsSum(make(8)) == 0.875, "endsSum(make(8))");
    assert(sameBothWays(make(8)) ? 1 : 0 == 0, "sameBothWays(make(8)) ? 1 : 0");
    assert(sameBothWays(mirrored(8)) ? 1 : 0 == 1, "sameBothWays(mirrored(8)) ? 1 : 0");
    assert(filledFromEnds(make(8), 0) == 8000084, "filledFromEnds(make(8), 0)");
    assert(filledFromEnds(make(8), 1) == 9000096.25, "filledFromEnds(make(8), 1)");
    assert(reversed(make(9)) == 9000016.5, "reversed(make(9))");
    assert(reversedWhile(make(9)) == 9000016.5, "reversedWhile(make(9))");
    assert(endsSum(make(9)) == 6.6875, "endsSum(make(9))");
    assert(sameBothWays(make(9)) ? 1 : 0 == 0, "sameBothWays(make(9)) ? 1 : 0");
    assert(sameBothWays(mirrored(9)) ? 1 : 0 == 1, "sameBothWays(mirrored(9)) ? 1 : 0");
    assert(filledFromEnds(make(9), 0) == 9000096.25, "filledFromEnds(make(9), 0)");
    assert(filledFromEnds(make(9), 1) == 10000165, "filledFromEnds(make(9), 1)");
    assert(reversed(make(64)) == 64001474.5, "reversed(make(64))");
    assert(reversedWhile(make(64)) == 64001474.5, "reversedWhile(make(64))");
    assert(endsSum(make(64)) == 18.3125, "endsSum(make(64))");
    assert(sameBothWays(make(64)) ? 1 : 0 == 0, "sameBothWays(make(64)) ? 1 : 0");
    assert(sameBothWays(mirrored(64)) ? 1 : 0 == 1, "sameBothWays(mirrored(64)) ? 1 : 0");
    assert(filledFromEnds(make(64), 0) == 64043680, "filledFromEnds(make(64), 0)");
    assert(filledFromEnds(make(64), 1) == 65044778.25, "filledFromEnds(make(64), 1)");
    assert(reversed(make(65)) == 65001523, "reversed(make(65))");
    assert(reversedWhile(make(65)) == 65001523, "reversedWhile(make(65))");
    assert(endsSum(make(65)) == 59.6875, "endsSum(make(65))");
    assert(sameBothWays(make(65)) ? 1 : 0 == 0, "sameBothWays(make(65)) ? 1 : 0");
    assert(sameBothWays(mirrored(65)) ? 1 : 0 == 1, "sameBothWays(mirrored(65)) ? 1 : 0");
    assert(filledFromEnds(make(65), 0) == 65044778.25, "filledFromEnds(make(65), 0)");
    assert(filledFromEnds(make(65), 1) == 66047905, "filledFromEnds(make(65), 1)");
    assert(reversed(make(1000)) == 1000374118, "reversed(make(1000))");
    assert(reversedWhile(make(1000)) == 1000374118, "reversedWhile(make(1000))");
    assert(endsSum(make(1000)) == -434.625, "endsSum(make(1000))");
    assert(sameBothWays(make(1000)) ? 1 : 0 == 0, "sameBothWays(make(1000)) ? 1 : 0");
    assert(sameBothWays(mirrored(1000)) ? 1 : 0 == 1, "sameBothWays(mirrored(1000)) ? 1 : 0");
    assert(filledFromEnds(make(1000), 0) == 1166666500, "filledFromEnds(make(1000), 0)");
    assert(filledFromEnds(make(1000), 1) == 1167915999, "filledFromEnds(make(1000), 1)");
    assert(reversed(make(1001)) == 1001374865, "reversed(make(1001))");
    assert(reversedWhile(make(1001)) == 1001374865, "reversedWhile(make(1001))");
    assert(endsSum(make(1001)) == 874, "endsSum(make(1001))");
    assert(sameBothWays(make(1001)) ? 1 : 0 == 0, "sameBothWays(make(1001)) ? 1 : 0");
    assert(sameBothWays(mirrored(1001)) ? 1 : 0 == 1, "sameBothWays(mirrored(1001)) ? 1 : 0");
    assert(filledFromEnds(make(1001), 0) == 1167915999, "filledFromEnds(make(1001), 0)");
    assert(filledFromEnds(make(1001), 1) == 1169668501, "filledFromEnds(make(1001), 1)");
    assert(reversedBetween(make(10), 0, 9) == 10000023.5, "reversedBetween(make(10), 0, 9)");
    assert(reversedBetween(make(10), 2, 7) == 10000067, "reversedBetween(make(10), 2, 7)");
    assert(reversedBetween(make(10), 3, 3) == 10000053.5, "reversedBetween(make(10), 3, 3)");
    assert(reversedBetween(make(10), 7, 2) == 10000053.5, "reversedBetween(make(10), 7, 2)");
    assert(reversedBetween(make(10), 0, 0) == 10000053.5, "reversedBetween(make(10), 0, 0)");
    assert(reversedBetween(make(100), 10, 89) == 100003649.25, "reversedBetween(make(100), 10, 89)");
    assert(reversedBetween(make(100), 0, 50) == 100003706, "reversedBetween(make(100), 0, 50)");
    assert(reversedBetween(make(100), 49, 50) == 100003745, "reversedBetween(make(100), 49, 50)");
    assert(reversedBetween(make(100), 98, 99) == 100003745, "reversedBetween(make(100), 98, 99)");
    assert(reversedBetween(make(1000), 1, 998) == 1000374367.75, "reversedBetween(make(1000), 1, 998)");
    assert(reversedBetween(make(7), 0, 6) == 7000007.5, "reversedBetween(make(7), 0, 6)");
    assert(reversedBetween(make(7), 6, 0) == 7000036.5, "reversedBetween(make(7), 6, 0)");

    print("done.");
}
