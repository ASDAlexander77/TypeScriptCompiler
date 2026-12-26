// A typed array at an index that is not the loop's counter (a binary search's middle, 2 * i, a bin worked out from
// a value) keeps its window test; what the view is made of - its store, the store's array, the array's data - is
// read once in front of the loop and not behind the test at each access (#2548). The values say nothing changed
// where the loop does write what it reads.
class Box {
    items: number[];
    constructor(items: number[]) { this.items = items; }
}

export function search(a: Int32Array, key: int): int {
    let lo = 0, hi = a.length;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

export function interleave(a: Float64Array, b: Float64Array, o: Float64Array): void {
    for (let i = 0; i < a.length; i++) {
        o[2 * i] = a[i];
        o[2 * i + 1] = b[i];
    }
}

export function bins(a: number[], h: Int32Array): void {
    for (let i = 0; i < a.length; i++) h[(a[i] * 4) | 0]++;
}

// the loop stores the field it reads: the read stays where it is
function grown(b: Box): number {
    let s: number = 0;
    for (let i = 0; i < 6; i++) {
        if (i == 3) b.items = [10, 20, 30, 40, 50, 60];
        s += b.items[i];
    }
    return s;
}

function main() {
    const sorted = new Int32Array(1000);
    for (let i = 0; i < 1000; i++) sorted[i] = i * 3;
    for (let k = -2; k < 3005; k += 7) {
        let want = 0;
        while (want < 1000 && sorted[want] < k) want++;
        assert(search(sorted, k) == want, "search");
    }
    assert(search(new Int32Array(0), 5) == 0, "search of none");

    const a = new Float64Array(100), b = new Float64Array(100), o = new Float64Array(200);
    for (let i = 0; i < 100; i++) { a[i] = i + 0.5; b[i] = -i; }
    interleave(a, b, o);
    for (let i = 0; i < 100; i++) assert(o[2 * i] == i + 0.5 && o[2 * i + 1] == -i, "interleave");
    // the output shorter than the loop asks: the writes past its end are dropped
    const short = new Float64Array(7);
    interleave(a, b, short);
    assert(short[6] == 3.5 && short[5] == -2 && short.length == 7, "short output");
    interleave(new Float64Array(0), b, short);
    assert(short[0] == 0.5, "nothing written");

    const values: number[] = [];
    for (let i = 0; i < 500; i++) values.push((i * 7) % 13 * 0.5);
    const h = new Int32Array(32);
    bins(values, h);
    let total = 0;
    for (let i = 0; i < 32; i++) total += h[i];
    assert(total == 500 && h[0] == 39 && h[2] == 39 && h[24] == 38 && h[1] == 0, "bins");
    // a window of a longer buffer: its own first element and count
    const whole = new Int32Array(64);
    const part = whole.subarray(8, 24);
    bins(values, part);
    assert(whole[8] == 39 && whole[7] == 0 && whole[24] == 0 && whole[8 + 14] == 39 && whole[8 + 12] == 38, "bins of a window");

    assert(grown(new Box([1, 2, 3, 4, 5, 6])) == 156, "field stored in the loop");

    print("done.");
}
