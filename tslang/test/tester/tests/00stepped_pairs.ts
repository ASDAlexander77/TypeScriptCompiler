// Elements taken two (three) at a time, `for (let i = 0; i + 1 < n; i += 2) { o[i] = ...; o[i + 1] = ... }` (#2525,
// #2526: under `a.length`, three at a time, -mm=own):
// the store's index is the latch's value and a constant, and the loop gets its copy with no growth
// (ArrayGrowVersioningPass). quick-shapes-ir.cmake reads the IR; main holds every form against what Node gives: the
// target as long as the source, shorter (it grows), empty, the same array, counts of both parities and below 0.

export function sumsAndDifferences(a: number[], o: number[], n: int): void {
    for (let i = 0; i + 1 < n; i += 2) {
        o[i] = a[i] + a[i + 1];
        o[i + 1] = a[i] - a[i + 1];
    }
}

// the same under a latch on i
export function sumsAndDifferencesTo(a: number[], o: number[], n: int): void {
    for (let i = 0; i < n; i += 2) {
        o[i] = a[i] + a[i + 1];
        o[i + 1] = a[i] - a[i + 1];
    }
}

export function firstOfEach(a: number[], o: number[], n: int): void {
    for (let i = 0; i + 1 < n; i += 2) o[i] = a[i] - a[i + 1];
}

export function secondOfEach(a: number[], o: number[], n: int): void {
    for (let i = 0; i < n; i += 2) o[i + 1] = a[i];
}

export function swapEach(a: number[], n: int): void {
    for (let i = 0; i + 1 < n; i += 2) {
        const t = a[i];
        a[i] = a[i + 1];
        a[i + 1] = t;
    }
}

// under the source's own length
export function pairsUnderLength(a: number[], o: number[]): void {
    for (let i = 0; i + 1 < a.length; i += 2) {
        o[i] = a[i] + a[i + 1];
        o[i + 1] = a[i] - a[i + 1];
    }
}

// in place, under the array's own length
export function swapUnderLength(a: number[]): void {
    for (let i = 0; i + 1 < a.length; i += 2) {
        const t = a[i];
        a[i] = a[i + 1];
        a[i + 1] = t;
    }
}

export function threes(a: number[], o: number[], n: int): void {
    for (let i = 0; i + 2 < n; i += 3) {
        o[i] = a[i + 2];
        o[i + 1] = a[i];
        o[i + 2] = a[i + 1];
    }
}

function make(n: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(((i * 7) % 23) * 0.25 - 2);
    return a;
}

// what a holds, and how long it is
function sig(a: number[]): number {
    let s: number = a.length * 1000000;
    for (let i = 0; i < a.length; i++) s += a[i] * (i + 1);
    return s;
}

function both(a: number[], o: number[], n: int): number { sumsAndDifferences(a, o, n); return sig(o); }
function bothTo(a: number[], o: number[], n: int): number { sumsAndDifferencesTo(a, o, n); return sig(o); }
function first(a: number[], o: number[], n: int): number { firstOfEach(a, o, n); return sig(o); }
function second(a: number[], o: number[], n: int): number { secondOfEach(a, o, n); return sig(o); }
function swapped(a: number[], n: int): number { swapEach(a, n); return sig(a); }
function byThrees(a: number[], o: number[], n: int): number { threes(a, o, n); return sig(o); }
function bothLength(a: number[], o: number[]): number { pairsUnderLength(a, o); return sig(o); }
function swappedLength(a: number[]): number { swapUnderLength(a); return sig(a); }
function inPlace(a: number[], n: int): number { sumsAndDifferences(a, a, n); return sig(a); }

function main() {
    assert(both(make(0), make(0), 0) == 0, "both(make(0), make(0), 0)");
    assert(bothLength(make(0), make(0)) == 0, "bothLength(make(0), make(0))");
    assert(swappedLength(make(0)) == 0, "swappedLength(make(0))");
    assert(bothTo(make(0), make(0), 0) == 0, "bothTo(make(0), make(0), 0)");
    assert(first(make(0), make(0), 0) == 0, "first(make(0), make(0), 0)");
    assert(second(make(0), make(0), 0) == 0, "second(make(0), make(0), 0)");
    assert(swapped(make(0), 0) == 0, "swapped(make(0), 0)");
    assert(inPlace(make(0), 0) == 0, "inPlace(make(0), 0)");
    assert(byThrees(make(0), make(0), 0) == 0, "byThrees(make(0), make(0), 0)");
    assert(both(make(1), make(1), 1) == 999998, "both(make(1), make(1), 1)");
    assert(bothLength(make(1), make(1)) == 999998, "bothLength(make(1), make(1))");
    assert(swappedLength(make(1)) == 999998, "swappedLength(make(1))");
    assert(first(make(1), make(1), 1) == 999998, "first(make(1), make(1), 1)");
    assert(second(make(1), make(1), 1) == 1999994, "second(make(1), make(1), 1)");
    assert(swapped(make(1), 1) == 999998, "swapped(make(1), 1)");
    assert(inPlace(make(1), 1) == 999998, "inPlace(make(1), 1)");
    assert(byThrees(make(1), make(1), 1) == 999998, "byThrees(make(1), make(1), 1)");
    assert(both(make(2), make(2), 2) == 1999994.25, "both(make(2), make(2), 2)");
    assert(bothLength(make(2), make(2)) == 1999994.25, "bothLength(make(2), make(2))");
    assert(swappedLength(make(2)) == 1999995.75, "swappedLength(make(2))");
    assert(bothTo(make(2), make(2), 2) == 1999994.25, "bothTo(make(2), make(2), 2)");
    assert(first(make(2), make(2), 2) == 1999997.75, "first(make(2), make(2), 2)");
    assert(second(make(2), make(2), 2) == 1999994, "second(make(2), make(2), 2)");
    assert(swapped(make(2), 2) == 1999995.75, "swapped(make(2), 2)");
    assert(inPlace(make(2), 2) == 1999993.75, "inPlace(make(2), 2)");
    assert(byThrees(make(2), make(2), 2) == 1999997.5, "byThrees(make(2), make(2), 2)");
    assert(both(make(3), make(3), 3) == 2999998.75, "both(make(3), make(3), 3)");
    assert(bothLength(make(3), make(3)) == 2999998.75, "bothLength(make(3), make(3))");
    assert(swappedLength(make(3)) == 3000000.25, "swappedLength(make(3))");
    assert(first(make(3), make(3), 3) == 3000002.25, "first(make(3), make(3), 3)");
    assert(second(make(3), make(3), 3) == 4000004.5, "second(make(3), make(3), 3)");
    assert(swapped(make(3), 3) == 3000000.25, "swapped(make(3), 3)");
    assert(inPlace(make(3), 3) == 2999998.25, "inPlace(make(3), 3)");
    assert(byThrees(make(3), make(3), 3) == 2999996.75, "byThrees(make(3), make(3), 3)");
    assert(both(make(8), make(8), 8) == 8000034.75, "both(make(8), make(8), 8)");
    assert(bothLength(make(8), make(8)) == 8000034.75, "bothLength(make(8), make(8))");
    assert(swappedLength(make(8)) == 8000025.25, "swappedLength(make(8))");
    assert(bothTo(make(8), make(8), 8) == 8000034.75, "bothTo(make(8), make(8), 8)");
    assert(first(make(8), make(8), 8) == 8000020.75, "first(make(8), make(8), 8)");
    assert(second(make(8), make(8), 8) == 8000037.5, "second(make(8), make(8), 8)");
    assert(swapped(make(8), 8) == 8000025.25, "swapped(make(8), 8)");
    assert(inPlace(make(8), 8) == 8000043.25, "inPlace(make(8), 8)");
    assert(byThrees(make(8), make(8), 8) == 8000021.75, "byThrees(make(8), make(8), 8)");
    assert(both(make(9), make(9), 9) == 9000039.25, "both(make(9), make(9), 9)");
    assert(bothLength(make(9), make(9)) == 9000039.25, "bothLength(make(9), make(9))");
    assert(swappedLength(make(9)) == 9000029.75, "swappedLength(make(9))");
    assert(first(make(9), make(9), 9) == 9000025.25, "first(make(9), make(9), 9)");
    assert(second(make(9), make(9), 9) == 10000047, "second(make(9), make(9), 9)");
    assert(swapped(make(9), 9) == 9000029.75, "swapped(make(9), 9)");
    assert(inPlace(make(9), 9) == 9000047.75, "inPlace(make(9), 9)");
    assert(byThrees(make(9), make(9), 9) == 9000026.75, "byThrees(make(9), make(9), 9)");
    assert(both(make(9), make(9), 8) == 9000039.25, "both(make(9), make(9), 8)");
    assert(bothTo(make(9), make(9), 8) == 9000039.25, "bothTo(make(9), make(9), 8)");
    assert(first(make(9), make(9), 8) == 9000025.25, "first(make(9), make(9), 8)");
    assert(second(make(9), make(9), 8) == 9000042, "second(make(9), make(9), 8)");
    assert(swapped(make(9), 8) == 9000029.75, "swapped(make(9), 8)");
    assert(inPlace(make(9), 8) == 9000047.75, "inPlace(make(9), 8)");
    assert(byThrees(make(9), make(9), 8) == 9000026.25, "byThrees(make(9), make(9), 8)");
    assert(both(make(64), make(64), 64) == 64001549.25, "both(make(64), make(64), 64)");
    assert(bothLength(make(64), make(64)) == 64001549.25, "bothLength(make(64), make(64))");
    assert(swappedLength(make(64)) == 64001625, "swappedLength(make(64))");
    assert(bothTo(make(64), make(64), 64) == 64001549.25, "bothTo(make(64), make(64), 64)");
    assert(first(make(64), make(64), 64) == 64000802.75, "first(make(64), make(64), 64)");
    assert(second(make(64), make(64), 64) == 64001575.25, "second(make(64), make(64), 64)");
    assert(swapped(make(64), 64) == 64001625, "swapped(make(64), 64)");
    assert(inPlace(make(64), 64) == 64002401.75, "inPlace(make(64), 64)");
    assert(byThrees(make(64), make(64), 64) == 64001639.75, "byThrees(make(64), make(64), 64)");
    assert(both(make(65), make(65), 65) == 65001598, "both(make(65), make(65), 65)");
    assert(bothLength(make(65), make(65)) == 65001598, "bothLength(make(65), make(65))");
    assert(swappedLength(make(65)) == 65001673.75, "swappedLength(make(65))");
    assert(first(make(65), make(65), 65) == 65000851.5, "first(make(65), make(65), 65)");
    assert(second(make(65), make(65), 65) == 66001673.5, "second(make(65), make(65), 65)");
    assert(swapped(make(65), 65) == 65001673.75, "swapped(make(65), 65)");
    assert(inPlace(make(65), 65) == 65002450.5, "inPlace(make(65), 65)");
    assert(byThrees(make(65), make(65), 65) == 65001688.5, "byThrees(make(65), make(65), 65)");
    assert(both(make(1000), make(1000), 1000) == 1000375537, "both(make(1000), make(1000), 1000)");
    assert(bothLength(make(1000), make(1000)) == 1000375537, "bothLength(make(1000), make(1000))");
    assert(swappedLength(make(1000)) == 1000373628, "swappedLength(make(1000))");
    assert(bothTo(make(1000), make(1000), 1000) == 1000375537, "bothTo(make(1000), make(1000), 1000)");
    assert(first(make(1000), make(1000), 1000) == 1000188143, "first(make(1000), make(1000), 1000)");
    assert(second(make(1000), make(1000), 1000) == 1000375911, "second(make(1000), make(1000), 1000)");
    assert(swapped(make(1000), 1000) == 1000373628, "swapped(make(1000), 1000)");
    assert(inPlace(make(1000), 1000) == 1000561397, "inPlace(make(1000), 1000)");
    assert(byThrees(make(1000), make(1000), 1000) == 1000373634.5, "byThrees(make(1000), make(1000), 1000)");
    assert(both(make(1001), make(1001), 1001) == 1001375537, "both(make(1001), make(1001), 1001)");
    assert(bothLength(make(1001), make(1001)) == 1001375537, "bothLength(make(1001), make(1001))");
    assert(swappedLength(make(1001)) == 1001373628, "swappedLength(make(1001))");
    assert(first(make(1001), make(1001), 1001) == 1001188143, "first(make(1001), make(1001), 1001)");
    assert(second(make(1001), make(1001), 1001) == 1002375911, "second(make(1001), make(1001), 1001)");
    assert(swapped(make(1001), 1001) == 1001373628, "swapped(make(1001), 1001)");
    assert(inPlace(make(1001), 1001) == 1001561397, "inPlace(make(1001), 1001)");
    assert(byThrees(make(1001), make(1001), 1001) == 1001373634.5, "byThrees(make(1001), make(1001), 1001)");
    assert(both(make(1000), make(1000), 500) == 1000374833, "both(make(1000), make(1000), 500)");
    assert(bothTo(make(1000), make(1000), 500) == 1000374833, "bothTo(make(1000), make(1000), 500)");
    assert(first(make(1000), make(1000), 500) == 1000326759.5, "first(make(1000), make(1000), 500)");
    assert(second(make(1000), make(1000), 500) == 1000375021.5, "second(make(1000), make(1000), 500)");
    assert(swapped(make(1000), 500) == 1000373628.5, "swapped(make(1000), 500)");
    assert(inPlace(make(1000), 500) == 1000421891, "inPlace(make(1000), 500)");
    assert(byThrees(make(1000), make(1000), 500) == 1000373631.5, "byThrees(make(1000), make(1000), 500)");
    assert(both(make(1000), make(1000), -5) == 1000373629, "both(make(1000), make(1000), -5)");
    assert(bothTo(make(1000), make(1000), -5) == 1000373629, "bothTo(make(1000), make(1000), -5)");
    assert(first(make(1000), make(1000), -5) == 1000373629, "first(make(1000), make(1000), -5)");
    assert(second(make(1000), make(1000), -5) == 1000373629, "second(make(1000), make(1000), -5)");
    assert(swapped(make(1000), -5) == 1000373629, "swapped(make(1000), -5)");
    assert(inPlace(make(1000), -5) == 1000373629, "inPlace(make(1000), -5)");
    assert(byThrees(make(1000), make(1000), -5) == 1000373629, "byThrees(make(1000), make(1000), -5)");
    assert(both(make(8), make(0), 8) == 8000034.75, "both(make(8), make(0), 8)");
    assert(bothLength(make(8), make(0)) == 8000034.75, "bothLength(make(8), make(0))");
    assert(swappedLength(make(8)) == 8000025.25, "swappedLength(make(8))");
    assert(bothTo(make(8), make(0), 8) == 8000034.75, "bothTo(make(8), make(0), 8)");
    assert(both(make(9), make(0), 9) == 8000034.75, "both(make(9), make(0), 9)");
    assert(bothLength(make(9), make(0)) == 8000034.75, "bothLength(make(9), make(0))");
    assert(swappedLength(make(9)) == 9000029.75, "swappedLength(make(9))");
    assert(both(make(1000), make(0), 1000) == 1000375537, "both(make(1000), make(0), 1000)");
    assert(bothLength(make(1000), make(0)) == 1000375537, "bothLength(make(1000), make(0))");
    assert(swappedLength(make(1000)) == 1000373628, "swappedLength(make(1000))");
    assert(bothTo(make(1000), make(0), 1000) == 1000375537, "bothTo(make(1000), make(0), 1000)");
    assert(both(make(1000), make(10), 1000) == 1000375537, "both(make(1000), make(10), 1000)");
    assert(bothLength(make(1000), make(10)) == 1000375537, "bothLength(make(1000), make(10))");
    assert(swappedLength(make(1000)) == 1000373628, "swappedLength(make(1000))");
    assert(bothTo(make(1000), make(10), 1000) == 1000375537, "bothTo(make(1000), make(10), 1000)");
    assert(both(make(1000), make(999), 1000) == 1000375537, "both(make(1000), make(999), 1000)");
    assert(bothLength(make(1000), make(999)) == 1000375537, "bothLength(make(1000), make(999))");
    assert(swappedLength(make(1000)) == 1000373628, "swappedLength(make(1000))");
    assert(bothTo(make(1000), make(999), 1000) == 1000375537, "bothTo(make(1000), make(999), 1000)");
    assert(both(make(1000), make(501), 1000) == 1000375537, "both(make(1000), make(501), 1000)");
    assert(bothLength(make(1000), make(501)) == 1000375537, "bothLength(make(1000), make(501))");
    assert(swappedLength(make(1000)) == 1000373628, "swappedLength(make(1000))");
    assert(bothTo(make(1000), make(501), 1000) == 1000375537, "bothTo(make(1000), make(501), 1000)");

    print("done.");
}
