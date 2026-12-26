// An index that is the loop's counter times a constant (2 * i, 2 * i + 1, 3 * i + 2): the tests of it against the
// typed array's window all hold when they hold in the first and the last round, and the loop has a copy without
// them for a count that keeps every index inside (#2556). Any other count runs the loop as it was: a write
// outside the window is dropped, a read gives undefined - 0 in a number.
export function interleave(a: Float64Array, b: Float64Array, o: Float64Array): void {
    for (let i = 0; i < a.length; i++) {
        o[2 * i] = a[i];
        o[2 * i + 1] = b[i];
    }
}

export function evens(a: Int32Array, o: Int32Array): void {
    for (let i = 0; i < o.length; i++) o[i] = a[2 * i];
}

export function grey(rgb: Uint8Array, o: Uint8Array): void {
    for (let i = 0; i < o.length; i++) o[i] = (rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2]) / 3;
}

// the first index is -1: outside, so the copy is not the one run
function shifted(a: Float64Array, o: Float64Array): void {
    for (let i = 0; i < a.length; i++) o[2 * i - 1] = a[i];
}

function main() {
    const a = new Float64Array(100), b = new Float64Array(100), o = new Float64Array(200);
    for (let i = 0; i < 100; i++) { a[i] = i + 0.5; b[i] = -i; }
    interleave(a, b, o);
    for (let i = 0; i < 100; i++) assert(o[2 * i] == i + 0.5 && o[2 * i + 1] == -i, "interleave");

    // the output one short, and far too short: what does not fit is dropped
    const short = new Float64Array(199);
    interleave(a, b, short);
    assert(short[198] == 99.5 && short[197] == -98 && short.length == 199, "one short");
    const seven = new Float64Array(7);
    interleave(a, b, seven);
    assert(seven[6] == 3.5 && seven[5] == -2, "far too short");
    interleave(new Float64Array(0), b, seven);
    assert(seven[0] == 0.5, "nothing to do");
    // a window of a longer array: its own first element and count
    const whole = new Float64Array(210);
    const part = whole.subarray(5, 205);
    interleave(a, b, part);
    assert(whole[4] == 0 && whole[5] == 0.5 && whole[6] == 0 && whole[203] == 99.5 && whole[204] == -99 && whole[205] == 0, "a window");
    const tight = whole.subarray(5, 204);
    whole.fill(7);
    interleave(a, b, tight);
    assert(whole[203] == 99.5 && whole[204] == 7, "a window one short");

    const source = new Int32Array(21);
    for (let i = 0; i < 21; i++) source[i] = i * 10;
    const half = new Int32Array(10);
    evens(source, half);
    assert(half[0] == 0 && half[9] == 180, "evens");
    // more asked than the source has: the reads past its end are 0
    const more = new Int32Array(13);
    more.fill(-1);
    evens(source, more);
    assert(more[10] == 200 && more[11] == 0 && more[12] == 0, "reads past the end");

    const rgb = new Uint8Array(30);
    for (let i = 0; i < 30; i++) rgb[i] = i * 8;
    const g = new Uint8Array(10);
    grey(rgb, g);
    assert(g[0] == 8 && g[1] == 32 && g[9] == 224, "three at a time");

    const s = new Float64Array(8);
    shifted(new Float64Array([1, 2, 3, 4]), s);
    assert(s[0] == 0 && s[1] == 2 && s[3] == 3 && s[5] == 4 && s[7] == 0, "an index that starts outside");

    print("done.");
}
