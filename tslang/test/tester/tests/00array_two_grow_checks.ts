// Loops with more than one store that may grow an array (#2522: each store's growth is on the in-range side of
// the other's check, so the checks are versioned together), and a counter that goes up by more than one under an
// s32 bound (#2518). array-loop-vectorize-ir.cmake reads the optimized IR; main checks what the loops leave, in
// range and growing, against what Node gives (a place growth skips reads 0 here).

export function twoStores(a: number[], o: number[], p: number[], n: int) {
    for (let i = 0; i < n; i++) {
        o[i] = a[i] * 3;
        p[i] = a[i] + 1;
    }
}

export function threeStores(a: number[], o: number[], p: number[], q: number[]) {
    for (let i = 0; i < a.length; i++) {
        o[i] = a[i] * 3;
        p[i] = a[i] + 1;
        q[i] = a[i] - 1;
    }
}

export function twoDown(a: number[], o: number[], p: number[], n: int) {
    for (let i = n - 1; i >= 0; i--) {
        o[i] = a[i] * 3;
        p[i] = a[i] + 1;
    }
}

// two stores into one array, the second one element on
export function nextToo(a: number[], o: number[], n: int) {
    for (let i = 0; i < n - 1; i++) {
        o[i] = a[i] * 3;
        o[i + 1] = a[i] + 1;
    }
}

// an array reversed in place: two counters, or one and its mirror
export function swapEnds(a: number[], n: int) {
    for (let i = 0, j = n - 1; i < j; i++, j--) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

export function mirror(a: number[], n: int) {
    const h = n >> 1;
    for (let i = 0; i < h; i++) {
        const j = n - 1 - i;
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

// a counter that goes up by two, or three, under an s32 bound (#2518): the check counts in 64 bits, the latch in 32
export function everyOther(a: number[], o: number[], n: int, r: number) {
    for (let i = 0; i < n; i += 2) o[i] = a[i] * 3 + r;
}

export function everyThird(a: number[], o: number[], n: int, r: number) {
    for (let i = 1; i < n; i += 3) o[i] = a[i] * 3 + r;
}

// (the bound a variable of the file)
let upTo = 0;
export function everyOtherUpTo(a: number[], o: number[], r: number) {
    for (let i = 0; i < upTo; i += 2) o[i] = a[i] * 3 + r;
}

export function everyThirdUpTo(a: number[], o: number[], r: number) {
    for (let i = 1; i < upTo; i += 3) o[i] = a[i] * 3 + r;
}

function ramp(n: int, k: number): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i * k + 1);
    return a;
}

// the length and every element, each by its place
function sig(a: number[]): number {
    let s: number = a.length * 1000000;
    for (let i = 0; i < a.length; i++) s += (i + 1) * a[i];
    return s;
}

function main() {
    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(40, 7);
        twoStores(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoStores 40 into 40 and 40");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(40, 7);
        twoDown(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoDown 40 into 40 and 40");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(40, 7), q = ramp(40, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 40130380 && sig(p) == 40044280 && sig(q) == 40042640, "threeStores 40 into 40, 40 and 40");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5), p = ramp(40, 7);
        twoStores(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoStores 40 into 0 and 40");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5), p = ramp(40, 7);
        twoDown(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoDown 40 into 0 and 40");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5), p = ramp(40, 7), q = ramp(0, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 40130380 && sig(p) == 40044280 && sig(q) == 40042640, "threeStores 40 into 0, 40 and 0");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(0, 7);
        twoStores(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoStores 40 into 40 and 0");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(0, 7);
        twoDown(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoDown 40 into 40 and 0");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(0, 7), q = ramp(40, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 40130380 && sig(p) == 40044280 && sig(q) == 40042640, "threeStores 40 into 40, 0 and 40");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5), p = ramp(0, 7);
        twoStores(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoStores 40 into 0 and 0");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5), p = ramp(0, 7);
        twoDown(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 40044280, "twoDown 40 into 0 and 0");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5), p = ramp(0, 7), q = ramp(0, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 40130380 && sig(p) == 40044280 && sig(q) == 40042640, "threeStores 40 into 0, 0 and 0");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5), p = ramp(41, 7);
        twoStores(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 41055801, "twoStores 40 into 39 and 41");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5), p = ramp(41, 7);
        twoDown(a, o, p, 40);
        assert(sig(o) == 40130380 && sig(p) == 41055801, "twoDown 40 into 39 and 41");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5), p = ramp(41, 7), q = ramp(39, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 40130380 && sig(p) == 41055801 && sig(q) == 40042640, "threeStores 40 into 39, 41 and 39");
    }

    {
        const a = ramp(40, 2), o = ramp(100, 5), p = ramp(7, 7);
        twoStores(a, o, p, 40);
        assert(sig(o) == 101694510 && sig(p) == 40044280, "twoStores 40 into 100 and 7");
    }

    {
        const a = ramp(40, 2), o = ramp(100, 5), p = ramp(7, 7);
        twoDown(a, o, p, 40);
        assert(sig(o) == 101694510 && sig(p) == 40044280, "twoDown 40 into 100 and 7");
    }

    {
        const a = ramp(40, 2), o = ramp(100, 5), p = ramp(7, 7), q = ramp(100, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 101694510 && sig(p) == 40044280 && sig(q) == 100982810, "threeStores 40 into 100, 7 and 100");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5), p = ramp(0, 7);
        twoStores(a, o, p, 1);
        assert(sig(o) == 1000003 && sig(p) == 1000002, "twoStores 1 into 0 and 0");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5), p = ramp(0, 7);
        twoDown(a, o, p, 1);
        assert(sig(o) == 1000003 && sig(p) == 1000002, "twoDown 1 into 0 and 0");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5), p = ramp(0, 7), q = ramp(0, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 1000003 && sig(p) == 1000002 && sig(q) == 1000000, "threeStores 1 into 0, 0 and 0");
    }

    {
        const a = ramp(0, 2), o = ramp(3, 5), p = ramp(3, 7);
        twoStores(a, o, p, 0);
        assert(sig(o) == 3000046 && sig(p) == 3000062, "twoStores 0 into 3 and 3");
    }

    {
        const a = ramp(0, 2), o = ramp(3, 5), p = ramp(3, 7);
        twoDown(a, o, p, 0);
        assert(sig(o) == 3000046 && sig(p) == 3000062, "twoDown 0 into 3 and 3");
    }

    {
        const a = ramp(0, 2), o = ramp(3, 5), p = ramp(3, 7), q = ramp(3, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 3000046 && sig(p) == 3000062 && sig(q) == 3000030, "threeStores 0 into 3, 3 and 3");
    }

    {
        const a = ramp(37, 2), o = ramp(37, 5), p = ramp(36, 7);
        twoStores(a, o, p, 37);
        assert(sig(o) == 37103341 && sig(p) == 37035150, "twoStores 37 into 37 and 36");
    }

    {
        const a = ramp(37, 2), o = ramp(37, 5), p = ramp(36, 7);
        twoDown(a, o, p, 37);
        assert(sig(o) == 37103341 && sig(p) == 37035150, "twoDown 37 into 37 and 36");
    }

    {
        const a = ramp(37, 2), o = ramp(37, 5), p = ramp(36, 7), q = ramp(37, 3);
        threeStores(a, o, p, q);
        assert(sig(o) == 37103341 && sig(p) == 37035150 && sig(q) == 37033744, "threeStores 37 into 37, 36 and 37");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5);
        twoStores(a, o, o, 40);
        assert(sig(o) == 40044280, "twoStores, one array twice");
    }

    {
        const a = ramp(40, 2), o = ramp(9, 5);
        twoStores(a, o, o, 40);
        assert(sig(o) == 40044280, "twoStores, one array twice, grows");
    }

    {
        const a = ramp(40, 2), p = ramp(40, 5);
        twoStores(a, a, p, 40);
        assert(sig(a) == 40130380 && sig(p) == 40131200, "twoStores into the array it reads");
    }

    {
        const a = ramp(40, 2), p = ramp(3, 5);
        twoStores(a, p, a, 40);
        assert(sig(a) == 40044280 && sig(p) == 40130380, "twoStores into the array it reads, the other grows");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5), p = ramp(40, 7);
        twoStores(a, o, p, 17);
        assert(sig(o) == 40109358 && sig(p) == 40142053, "twoStores, part of the arrays");
    }

    {
        const a = ramp(40, 2), o = ramp(12, 5);
        twoDown(a, o, o, 40);
        assert(sig(o) == 40044280, "twoDown, one array twice");
    }

    {
        const a = ramp(40, 2), p = ramp(40, 5);
        twoDown(a, a, p, 40);
        assert(sig(a) == 40130380 && sig(p) == 40131200, "twoDown into the array it reads");
    }

    {
        const a = ramp(33, 2), o = ramp(33, 5), p = ramp(2, 7);
        threeStores(a, o, p, a);
        assert(sig(a) == 33023936 && sig(o) == 33073491 && sig(p) == 33025058, "threeStores, the read array written last");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5);
        nextToo(a, o, 40);
        assert(sig(o) == 40124020, "nextToo 40 into 40");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5);
        nextToo(a, o, 40);
        assert(sig(o) == 40124020, "nextToo 40 into 39");
    }

    {
        const a = ramp(40, 2), o = ramp(0, 5);
        nextToo(a, o, 40);
        assert(sig(o) == 40124020, "nextToo 40 into 0");
    }

    {
        const a = ramp(40, 2), o = ramp(100, 5);
        nextToo(a, o, 40);
        assert(sig(o) == 101688150, "nextToo 40 into 100");
    }

    {
        const a = ramp(2, 2), o = ramp(0, 5);
        nextToo(a, o, 2);
        assert(sig(o) == 2000007, "nextToo 2 into 0");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5);
        nextToo(a, o, 1);
        assert(sig(o) == 0, "nextToo 1 into 0");
    }

    {
        const a = ramp(0, 2), o = ramp(0, 5);
        nextToo(a, o, 0);
        assert(sig(o) == 0, "nextToo 0 into 0");
    }

    {
        const a = ramp(33, 2), o = ramp(20, 5);
        nextToo(a, o, 33);
        assert(sig(o) == 33069168, "nextToo 33 into 20");
    }

    {
        const a = ramp(12, 2);
        nextToo(a, a, 12);
        assert(sig(a) == 19373640, "nextToo into the array it reads");
    }

    {
        const a = ramp(40, 2);
        swapEnds(a, 40);
        assert(sig(a) == 40022140, "swapEnds 40 of 40");
    }

    {
        const a = ramp(40, 2);
        mirror(a, 40);
        assert(sig(a) == 40022140, "mirror 40 of 40");
    }

    {
        const a = ramp(41, 2);
        swapEnds(a, 41);
        assert(sig(a) == 41023821, "swapEnds 41 of 41");
    }

    {
        const a = ramp(41, 2);
        mirror(a, 41);
        assert(sig(a) == 41023821, "mirror 41 of 41");
    }

    {
        const a = ramp(40, 2);
        swapEnds(a, 17);
        assert(sig(a) == 40041828, "swapEnds 17 of 40");
    }

    {
        const a = ramp(40, 2);
        mirror(a, 17);
        assert(sig(a) == 40041828, "mirror 17 of 40");
    }

    {
        const a = ramp(40, 2);
        swapEnds(a, 2);
        assert(sig(a) == 40043458, "swapEnds 2 of 40");
    }

    {
        const a = ramp(40, 2);
        mirror(a, 2);
        assert(sig(a) == 40043458, "mirror 2 of 40");
    }

    {
        const a = ramp(40, 2);
        swapEnds(a, 1);
        assert(sig(a) == 40043460, "swapEnds 1 of 40");
    }

    {
        const a = ramp(40, 2);
        mirror(a, 1);
        assert(sig(a) == 40043460, "mirror 1 of 40");
    }

    {
        const a = ramp(40, 2);
        swapEnds(a, 0);
        assert(sig(a) == 40043460, "swapEnds 0 of 40");
    }

    {
        const a = ramp(40, 2);
        mirror(a, 0);
        assert(sig(a) == 40043460, "mirror 0 of 40");
    }

    {
        const a = ramp(2, 2);
        swapEnds(a, 2);
        assert(sig(a) == 2000005, "swapEnds 2 of 2");
    }

    {
        const a = ramp(2, 2);
        mirror(a, 2);
        assert(sig(a) == 2000005, "mirror 2 of 2");
    }

    {
        const a = ramp(1, 2);
        swapEnds(a, 1);
        assert(sig(a) == 1000001, "swapEnds 1 of 1");
    }

    {
        const a = ramp(1, 2);
        mirror(a, 1);
        assert(sig(a) == 1000001, "mirror 1 of 1");
    }

    {
        const a = ramp(4097, 2);
        swapEnds(a, 4097);
        assert(sig(a) == 27028666945, "swapEnds 4097 of 4097");
    }

    {
        const a = ramp(4097, 2);
        mirror(a, 4097);
        assert(sig(a) == 27028666945, "mirror 4097 of 4097");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5);
        everyOther(a, o, 40, 0.5);
        assert(sig(o) == 40118680, "everyOther 40 into 40");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5);
        everyThird(a, o, 40, 0.5);
        assert(sig(o) == 40114648, "everyThird 40 into 40");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5);
        upTo = 40;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 40118680, "everyOtherUpTo 40 into 40");
    }

    {
        const a = ramp(40, 2), o = ramp(40, 5);
        upTo = 40;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 40114648, "everyThirdUpTo 40 into 40");
    }

    {
        const a = ramp(41, 2), o = ramp(41, 5);
        everyOther(a, o, 41, 0.5);
        assert(sig(o) == 41128663.5, "everyOther 41 into 41");
    }

    {
        const a = ramp(41, 2), o = ramp(41, 5);
        everyThird(a, o, 41, 0.5);
        assert(sig(o) == 41124631.5, "everyThird 41 into 41");
    }

    {
        const a = ramp(41, 2), o = ramp(41, 5);
        upTo = 41;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 41128663.5, "everyOtherUpTo 41 into 41");
    }

    {
        const a = ramp(41, 2), o = ramp(41, 5);
        upTo = 41;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 41124631.5, "everyThirdUpTo 41 into 41");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5);
        everyOther(a, o, 40, 0.5);
        assert(sig(o) == 39110840, "everyOther 40 into 39");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5);
        everyThird(a, o, 40, 0.5);
        assert(sig(o) == 39106808, "everyThird 40 into 39");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5);
        upTo = 40;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 39110840, "everyOtherUpTo 40 into 39");
    }

    {
        const a = ramp(40, 2), o = ramp(39, 5);
        upTo = 40;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 39106808, "everyThirdUpTo 40 into 39");
    }

    {
        const a = ramp(40, 2), o = ramp(38, 5);
        everyOther(a, o, 40, 0.5);
        assert(sig(o) == 39110840, "everyOther 40 into 38");
    }

    {
        const a = ramp(40, 2), o = ramp(38, 5);
        everyThird(a, o, 40, 0.5);
        assert(sig(o) == 38099359, "everyThird 40 into 38");
    }

    {
        const a = ramp(40, 2), o = ramp(38, 5);
        upTo = 40;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 39110840, "everyOtherUpTo 40 into 38");
    }

    {
        const a = ramp(40, 2), o = ramp(38, 5);
        upTo = 40;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 38099359, "everyThirdUpTo 40 into 38");
    }

    {
        const a = ramp(41, 2), o = ramp(0, 5);
        everyOther(a, o, 41, 0.5);
        assert(sig(o) == 41072943.5, "everyOther 41 into 0");
    }

    {
        const a = ramp(41, 2), o = ramp(0, 5);
        everyThird(a, o, 41, 0.5);
        assert(sig(o) == 41050361.5, "everyThird 41 into 0");
    }

    {
        const a = ramp(41, 2), o = ramp(0, 5);
        upTo = 41;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 41072943.5, "everyOtherUpTo 41 into 0");
    }

    {
        const a = ramp(41, 2), o = ramp(0, 5);
        upTo = 41;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 41050361.5, "everyThirdUpTo 41 into 0");
    }

    {
        const a = ramp(40, 2), o = ramp(7, 5);
        everyOther(a, o, 40, 0.5);
        assert(sig(o) == 39063192, "everyOther 40 into 7");
    }

    {
        const a = ramp(40, 2), o = ramp(7, 5);
        everyThird(a, o, 40, 0.5);
        assert(sig(o) == 38040849, "everyThird 40 into 7");
    }

    {
        const a = ramp(40, 2), o = ramp(7, 5);
        upTo = 40;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 39063192, "everyOtherUpTo 40 into 7");
    }

    {
        const a = ramp(40, 2), o = ramp(7, 5);
        upTo = 40;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 38040849, "everyThirdUpTo 40 into 7");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5);
        everyOther(a, o, 1, 0.5);
        assert(sig(o) == 1000003.5, "everyOther 1 into 0");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5);
        everyThird(a, o, 1, 0.5);
        assert(sig(o) == 0, "everyThird 1 into 0");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5);
        upTo = 1;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 1000003.5, "everyOtherUpTo 1 into 0");
    }

    {
        const a = ramp(1, 2), o = ramp(0, 5);
        upTo = 1;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 0, "everyThirdUpTo 1 into 0");
    }

    {
        const a = ramp(0, 2), o = ramp(2, 5);
        everyOther(a, o, 0, 0.5);
        assert(sig(o) == 2000013, "everyOther 0 into 2");
    }

    {
        const a = ramp(0, 2), o = ramp(2, 5);
        everyThird(a, o, 0, 0.5);
        assert(sig(o) == 2000013, "everyThird 0 into 2");
    }

    {
        const a = ramp(0, 2), o = ramp(2, 5);
        upTo = 0;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 2000013, "everyOtherUpTo 0 into 2");
    }

    {
        const a = ramp(0, 2), o = ramp(2, 5);
        upTo = 0;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 2000013, "everyThirdUpTo 0 into 2");
    }

    {
        const a = ramp(2, 2), o = ramp(1, 5);
        everyOther(a, o, 2, 0.5);
        assert(sig(o) == 1000003.5, "everyOther 2 into 1");
    }

    {
        const a = ramp(2, 2), o = ramp(1, 5);
        everyThird(a, o, 2, 0.5);
        assert(sig(o) == 2000020, "everyThird 2 into 1");
    }

    {
        const a = ramp(2, 2), o = ramp(1, 5);
        upTo = 2;
        everyOtherUpTo(a, o, 0.5);
        assert(sig(o) == 1000003.5, "everyOtherUpTo 2 into 1");
    }

    {
        const a = ramp(2, 2), o = ramp(1, 5);
        upTo = 2;
        everyThirdUpTo(a, o, 0.5);
        assert(sig(o) == 2000020, "everyThirdUpTo 2 into 1");
    }

    {
        const a = ramp(40, 2);
        everyOther(a, a, 40, 0.5);
        assert(sig(a) == 40085500, "everyOther into the array it reads");
    }

    print("done.");
}
