// A value that comes round a loop as one of two (#2517). `if (a[i] > m) m = a[i]`: the loop is vectorized, with an
// element that is a NaN counted as the infinity that is never taken, entered when the start is no NaN; when it ends
// on a zero, a copy of the loop as it was says which zero. `if (a[i] > level) s += a[i]`: s + (the element or -0).
// `m = Math.max(m, a[i])` goes the way of the first (#2523). (CarriedSelectPass; quick-shapes-ir.cmake reads the IR.) main holds every form against what Node gives: NaNs at the
// start, among the elements and alone, infinities, and zeros of both signs in every order.

export function highest(a: number[]): number {
    let m = a[0];
    for (let i = 1; i < a.length; i++) if (a[i] > m) m = a[i];
    return m;
}

export function lowest(a: number[]): number {
    let m = a[0];
    for (let i = 1; i < a.length; i++) if (a[i] < m) m = a[i];
    return m;
}

export function highestOrSame(a: number[], from: number): number {
    let m = from;
    for (let i = 0; i < a.length; i++) if (a[i] >= m) m = a[i];
    return m;
}

// the test the other way round
export function lowestUnder(a: number[], from: number): number {
    let m = from;
    for (let i = 0; i < a.length; i++) if (m > a[i]) m = a[i];
    return m;
}

export function highestChosen(a: number[], from: number): number {
    let m = from;
    for (let i = 0; i < a.length; i++) m = a[i] > m ? a[i] : m;
    return m;
}

// not a maximum: an element that is a NaN is taken
export function notLower(a: number[], from: number): number {
    let m = from;
    for (let i = 0; i < a.length; i++) if (!(a[i] < m)) m = a[i];
    return m;
}

// both in one loop
export function spread(a: number[]): number {
    let low = a[0], high = a[0];
    for (let i = 1; i < a.length; i++) {
        if (a[i] < low) low = a[i];
        if (a[i] > high) high = a[i];
    }

    return high - low;
}

// where it is, too: the loop stays as it is
export function highestAt(a: number[]): number {
    let m = a[0], at = 0;
    for (let i = 1; i < a.length; i++) if (a[i] > m) { m = a[i]; at = i; }
    return at * 1000 + m;
}

// Math.max, Math.min: a NaN wins, and -0 is below 0 (#2523)
export function highMath(a: number[]): number {
    let m = a[0];
    for (let i = 1; i < a.length; i++) m = Math.max(m, a[i]);
    return m;
}

export function lowMath(a: number[], from: number): number {
    let m = from;
    for (let i = 0; i < a.length; i++) m = Math.min(a[i], m);
    return m;
}

export function spreadMath(a: number[]): number {
    let low = Infinity, high = -Infinity;
    for (let i = 0; i < a.length; i++) {
        low = Math.min(low, a[i]);
        high = Math.max(high, a[i]);
    }

    return high - low;
}

// of two, of three, of a list
export function ofTwo(x: number, y: number): string {
    return text(Math.max(x, y)) + "/" + text(Math.min(x, y)) + "/" + text(Math.max(x, y, 1)) + "/" + text(Math.min(...[x, y]));
}

export function sumAbove(a: number[], level: number): number {
    let s: number = 0;
    for (let i = 0; i < a.length; i++) if (a[i] > level) s += a[i];
    return s;
}

export function lessBelow(a: number[], level: number, from: number): number {
    let s = from;
    for (let i = 0; i < a.length; i++) if (a[i] < level) s -= a[i];
    return s;
}

function make(n: number, k: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(((i * k) % 23) * 0.25 - 2);
    return a;
}

// a with a[at] = value
function put(a: number[], at: number, value: number): number[] {
    a[at] = value;
    return a;
}

// a minus zero, which a literal may not be
function minusZero(): number {
    const one: number = -1;
    return one * 0;
}

function all(n: number, value: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(value);
    return a;
}

// which number, zeros apart
function text(x: number): string {
    if (x != x) return "NaN";
    if (x == 0) return 1 / x < 0 ? "-0" : "0";
    return "" + x;
}

// every form over a
function row(a: number[]): string {
    return text(highest(a))
        + " " + text(lowest(a))
        + " " + text(highestOrSame(a, -Infinity))
        + " " + text(highestOrSame(a, 0))
        + " " + text(highestOrSame(a, minusZero()))
        + " " + text(highestOrSame(a, NaN))
        + " " + text(lowestUnder(a, Infinity))
        + " " + text(lowestUnder(a, 0))
        + " " + text(lowestUnder(a, minusZero()))
        + " " + text(lowestUnder(a, NaN))
        + " " + text(highestChosen(a, -1))
        + " " + text(highestChosen(a, NaN))
        + " " + text(notLower(a, 0))
        + " " + text(spread(a))
        + " " + text(highestAt(a))
        + " " + text(highMath(a))
        + " " + text(lowMath(a, Infinity))
        + " " + text(lowMath(a, 0))
        + " " + text(lowMath(a, minusZero()))
        + " " + text(lowMath(a, NaN))
        + " " + text(spreadMath(a))
        + " " + text(sumAbove(a, 0.5))
        + " " + text(sumAbove(a, -Infinity))
        + " " + text(lessBelow(a, 0.5, 10))
        + " " + text(lessBelow(a, 0, minusZero()));
}

function main() {
    // one
    assert(row([5]) == "5 5 5 5 5 NaN 5 0 -0 NaN 5 NaN 5 0 5 5 5 0 -0 NaN 0 5 5 10 -0", "one");
    // two
    assert(row([5, 7]) == "7 5 7 7 7 NaN 5 0 -0 NaN 7 NaN 7 2 1007 7 5 0 -0 NaN 2 12 12 10 -0", "two");
    // few
    assert(row([3, -1, 4, 1, -5, 9, 2, -6]) == "9 -6 9 9 9 NaN -6 -6 -6 NaN 9 NaN 9 15 5009 9 -6 -6 -6 NaN 15 19 7 22 12", "few");
    // many
    assert(row(make(1000, 7)) == "3.5 -2 3.5 3.5 3.5 NaN -2 -2 -2 NaN 3.5 NaN 3.5 5.5 13003.5 3.5 -2 -2 -2 NaN 5.5 1107.25 747 392.25 393", "many");
    // many and three
    assert(row(make(1003, 5)) == "3.5 -2 3.5 3.5 3.5 NaN -2 -2 -2 NaN 3.5 NaN 3.5 5.5 9003.5 3.5 -2 -2 -2 NaN 5.5 1112.25 752.75 391.5 392.5", "many and three");
    // the highest first
    assert(row(put(make(500, 7), 0, 99)) == "99 -2 99 99 99 NaN -2 -2 -2 NaN 99 NaN 99 101 99 99 -2 -2 -2 NaN 101 654.75 477.5 198.25 193.5", "the highest first");
    // the highest last
    assert(row(put(make(500, 7), 499, 99)) == "99 -2 99 99 99 NaN -2 -2 -2 NaN 99 NaN 99 101 499099 99 -2 -2 -2 NaN 101 651.75 472.5 200.25 195.5", "the highest last");
    // the lowest in the tail
    assert(row(put(make(501, 7), 500, -99)) == "3.5 -99 3.5 3.5 3.5 NaN -99 -99 -99 NaN 3.5 NaN 3.5 102.5 13003.5 3.5 -99 -99 -99 NaN 102.5 555.75 277.5 299.25 294.5", "the lowest in the tail");
    // a NaN first
    assert(row(put(make(300, 7), 0, NaN)) == "NaN NaN 3.5 3.5 3.5 NaN -2 -2 -2 NaN 3.5 NaN 3.5 NaN NaN NaN NaN NaN NaN NaN NaN 331.5 224.25 123.75 117", "a NaN first");
    // a NaN second
    assert(row(put(make(300, 7), 1, NaN)) == "3.5 -2 3.5 3.5 3.5 NaN -2 -2 -2 NaN 3.5 NaN 3.5 5.5 13003.5 NaN NaN NaN NaN NaN NaN 331.5 222.5 125.5 118.75", "a NaN second");
    // a NaN in the middle
    assert(row(put(make(300, 7), 150, NaN)) == "3.5 -2 3.5 3.5 3.5 NaN -2 -2 -2 NaN 3.5 NaN 3.5 5.5 13003.5 NaN NaN NaN NaN NaN NaN 329.75 220.5 125.75 119", "a NaN in the middle");
    // a NaN last
    assert(row(put(make(300, 7), 299, NaN)) == "3.5 -2 3.5 3.5 3.5 NaN -2 -2 -2 NaN 3.5 NaN NaN 5.5 13003.5 NaN NaN NaN NaN NaN NaN 331.5 224.25 123.75 117", "a NaN last");
    // NaNs only
    assert(row(all(100, NaN)) == "NaN NaN -Infinity 0 -0 NaN Infinity 0 -0 NaN -1 NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN 0 0 10 -0", "NaNs only");
    // NaNs but one
    assert(row(put(all(100, NaN), 61, 3)) == "NaN NaN 3 3 3 NaN 3 0 -0 NaN 3 NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN 3 3 10 -0", "NaNs but one");
    // infinite
    assert(row(put(put(make(200, 3), 20, Infinity), 120, -Infinity)) == "Infinity -Infinity Infinity Infinity Infinity NaN -Infinity -Infinity -Infinity NaN Infinity NaN Infinity Infinity Infinity Infinity -Infinity -Infinity -Infinity NaN Infinity Infinity Infinity Infinity Infinity", "infinite");
    // zeros
    assert(row(all(64, 0)) == "0 0 0 0 0 NaN 0 0 -0 NaN 0 NaN 0 0 0 0 0 0 -0 NaN 0 0 0 10 -0", "zeros");
    // minus zeros
    assert(row(all(64, minusZero())) == "-0 -0 -0 -0 -0 NaN -0 0 -0 NaN -0 NaN -0 0 0 -0 -0 -0 -0 NaN 0 0 0 10 -0", "minus zeros");
    // zeros, a minus zero first
    assert(row(put(all(64, 0), 0, minusZero())) == "-0 -0 0 0 0 NaN -0 0 -0 NaN -0 NaN 0 0 0 0 -0 -0 -0 NaN 0 0 0 10 -0", "zeros, a minus zero first");
    // zeros, a minus zero late
    assert(row(put(all(64, 0), 41, minusZero())) == "0 0 0 0 0 NaN 0 0 -0 NaN 0 NaN 0 0 0 0 -0 -0 -0 NaN 0 0 0 10 -0", "zeros, a minus zero late");
    // minus zeros, a zero first
    assert(row(put(all(64, minusZero()), 0, 0)) == "0 0 -0 -0 -0 NaN 0 0 -0 NaN 0 NaN -0 0 0 0 -0 -0 -0 NaN 0 0 0 10 -0", "minus zeros, a zero first");
    // minus zeros, a zero late
    assert(row(put(all(64, minusZero()), 41, 0)) == "-0 -0 -0 -0 -0 NaN -0 0 -0 NaN -0 NaN -0 0 0 0 -0 -0 -0 NaN 0 0 0 10 -0", "minus zeros, a zero late");
    // below zero, a minus zero
    assert(row(put(all(70, -3), 33, minusZero())) == "-0 -3 -0 -0 -0 NaN -3 -3 -3 NaN -0 NaN -0 3 33000 -0 -3 -3 -3 NaN 3 0 -207 217 207", "below zero, a minus zero");
    // above zero, a minus zero
    assert(row(put(all(70, 3), 33, minusZero())) == "3 -0 3 3 3 NaN -0 0 -0 NaN 3 NaN 3 3 3 3 -0 -0 -0 NaN 3 207 207 10 -0", "above zero, a minus zero");
    // below zero, a zero and a minus zero
    assert(row(put(put(all(70, -3), 60, minusZero()), 12, 0)) == "0 -3 -0 -0 -0 NaN -3 -3 -3 NaN 0 NaN -0 3 12000 0 -3 -3 -3 NaN 3 0 -204 214 204", "below zero, a zero and a minus zero");
    // above zero, a minus zero and a zero
    assert(row(put(put(all(70, 3), 12, minusZero()), 60, 0)) == "3 -0 3 3 3 NaN -0 0 -0 NaN 3 NaN 3 3 3 3 -0 -0 -0 NaN 3 204 204 10 -0", "above zero, a minus zero and a zero");
    // zeros and a NaN
    assert(row(put(put(all(64, 0), 7, NaN), 30, minusZero())) == "0 0 0 0 0 NaN 0 0 -0 NaN 0 NaN 0 0 0 NaN NaN NaN NaN NaN NaN 0 0 10 -0", "zeros and a NaN");

    // Math.max and Math.min of two
    assert(ofTwo(0, 0) == "0/0/1/0", "ofTwo(0, 0)");
    assert(ofTwo(0, minusZero()) == "0/-0/1/-0", "ofTwo(0, minusZero())");
    assert(ofTwo(0, 1) == "1/0/1/0", "ofTwo(0, 1)");
    assert(ofTwo(0, -1) == "0/-1/1/-1", "ofTwo(0, -1)");
    assert(ofTwo(0, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(0, NaN)");
    assert(ofTwo(0, Infinity) == "Infinity/0/Infinity/0", "ofTwo(0, Infinity)");
    assert(ofTwo(0, -Infinity) == "0/-Infinity/1/-Infinity", "ofTwo(0, -Infinity)");
    assert(ofTwo(0, 2.5) == "2.5/0/2.5/0", "ofTwo(0, 2.5)");
    assert(ofTwo(minusZero(), 0) == "0/-0/1/-0", "ofTwo(minusZero(), 0)");
    assert(ofTwo(minusZero(), minusZero()) == "-0/-0/1/-0", "ofTwo(minusZero(), minusZero())");
    assert(ofTwo(minusZero(), 1) == "1/-0/1/-0", "ofTwo(minusZero(), 1)");
    assert(ofTwo(minusZero(), -1) == "-0/-1/1/-1", "ofTwo(minusZero(), -1)");
    assert(ofTwo(minusZero(), NaN) == "NaN/NaN/NaN/NaN", "ofTwo(minusZero(), NaN)");
    assert(ofTwo(minusZero(), Infinity) == "Infinity/-0/Infinity/-0", "ofTwo(minusZero(), Infinity)");
    assert(ofTwo(minusZero(), -Infinity) == "-0/-Infinity/1/-Infinity", "ofTwo(minusZero(), -Infinity)");
    assert(ofTwo(minusZero(), 2.5) == "2.5/-0/2.5/-0", "ofTwo(minusZero(), 2.5)");
    assert(ofTwo(1, 0) == "1/0/1/0", "ofTwo(1, 0)");
    assert(ofTwo(1, minusZero()) == "1/-0/1/-0", "ofTwo(1, minusZero())");
    assert(ofTwo(1, 1) == "1/1/1/1", "ofTwo(1, 1)");
    assert(ofTwo(1, -1) == "1/-1/1/-1", "ofTwo(1, -1)");
    assert(ofTwo(1, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(1, NaN)");
    assert(ofTwo(1, Infinity) == "Infinity/1/Infinity/1", "ofTwo(1, Infinity)");
    assert(ofTwo(1, -Infinity) == "1/-Infinity/1/-Infinity", "ofTwo(1, -Infinity)");
    assert(ofTwo(1, 2.5) == "2.5/1/2.5/1", "ofTwo(1, 2.5)");
    assert(ofTwo(-1, 0) == "0/-1/1/-1", "ofTwo(-1, 0)");
    assert(ofTwo(-1, minusZero()) == "-0/-1/1/-1", "ofTwo(-1, minusZero())");
    assert(ofTwo(-1, 1) == "1/-1/1/-1", "ofTwo(-1, 1)");
    assert(ofTwo(-1, -1) == "-1/-1/1/-1", "ofTwo(-1, -1)");
    assert(ofTwo(-1, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(-1, NaN)");
    assert(ofTwo(-1, Infinity) == "Infinity/-1/Infinity/-1", "ofTwo(-1, Infinity)");
    assert(ofTwo(-1, -Infinity) == "-1/-Infinity/1/-Infinity", "ofTwo(-1, -Infinity)");
    assert(ofTwo(-1, 2.5) == "2.5/-1/2.5/-1", "ofTwo(-1, 2.5)");
    assert(ofTwo(NaN, 0) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, 0)");
    assert(ofTwo(NaN, minusZero()) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, minusZero())");
    assert(ofTwo(NaN, 1) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, 1)");
    assert(ofTwo(NaN, -1) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, -1)");
    assert(ofTwo(NaN, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, NaN)");
    assert(ofTwo(NaN, Infinity) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, Infinity)");
    assert(ofTwo(NaN, -Infinity) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, -Infinity)");
    assert(ofTwo(NaN, 2.5) == "NaN/NaN/NaN/NaN", "ofTwo(NaN, 2.5)");
    assert(ofTwo(Infinity, 0) == "Infinity/0/Infinity/0", "ofTwo(Infinity, 0)");
    assert(ofTwo(Infinity, minusZero()) == "Infinity/-0/Infinity/-0", "ofTwo(Infinity, minusZero())");
    assert(ofTwo(Infinity, 1) == "Infinity/1/Infinity/1", "ofTwo(Infinity, 1)");
    assert(ofTwo(Infinity, -1) == "Infinity/-1/Infinity/-1", "ofTwo(Infinity, -1)");
    assert(ofTwo(Infinity, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(Infinity, NaN)");
    assert(ofTwo(Infinity, Infinity) == "Infinity/Infinity/Infinity/Infinity", "ofTwo(Infinity, Infinity)");
    assert(ofTwo(Infinity, -Infinity) == "Infinity/-Infinity/Infinity/-Infinity", "ofTwo(Infinity, -Infinity)");
    assert(ofTwo(Infinity, 2.5) == "Infinity/2.5/Infinity/2.5", "ofTwo(Infinity, 2.5)");
    assert(ofTwo(-Infinity, 0) == "0/-Infinity/1/-Infinity", "ofTwo(-Infinity, 0)");
    assert(ofTwo(-Infinity, minusZero()) == "-0/-Infinity/1/-Infinity", "ofTwo(-Infinity, minusZero())");
    assert(ofTwo(-Infinity, 1) == "1/-Infinity/1/-Infinity", "ofTwo(-Infinity, 1)");
    assert(ofTwo(-Infinity, -1) == "-1/-Infinity/1/-Infinity", "ofTwo(-Infinity, -1)");
    assert(ofTwo(-Infinity, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(-Infinity, NaN)");
    assert(ofTwo(-Infinity, Infinity) == "Infinity/-Infinity/Infinity/-Infinity", "ofTwo(-Infinity, Infinity)");
    assert(ofTwo(-Infinity, -Infinity) == "-Infinity/-Infinity/1/-Infinity", "ofTwo(-Infinity, -Infinity)");
    assert(ofTwo(-Infinity, 2.5) == "2.5/-Infinity/2.5/-Infinity", "ofTwo(-Infinity, 2.5)");
    assert(ofTwo(2.5, 0) == "2.5/0/2.5/0", "ofTwo(2.5, 0)");
    assert(ofTwo(2.5, minusZero()) == "2.5/-0/2.5/-0", "ofTwo(2.5, minusZero())");
    assert(ofTwo(2.5, 1) == "2.5/1/2.5/1", "ofTwo(2.5, 1)");
    assert(ofTwo(2.5, -1) == "2.5/-1/2.5/-1", "ofTwo(2.5, -1)");
    assert(ofTwo(2.5, NaN) == "NaN/NaN/NaN/NaN", "ofTwo(2.5, NaN)");
    assert(ofTwo(2.5, Infinity) == "Infinity/2.5/Infinity/2.5", "ofTwo(2.5, Infinity)");
    assert(ofTwo(2.5, -Infinity) == "2.5/-Infinity/2.5/-Infinity", "ofTwo(2.5, -Infinity)");
    assert(ofTwo(2.5, 2.5) == "2.5/2.5/2.5/2.5", "ofTwo(2.5, 2.5)");

    print("done.");
}
