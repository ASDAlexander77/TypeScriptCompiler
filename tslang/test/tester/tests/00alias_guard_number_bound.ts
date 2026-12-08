// Integer-bound guard (GitHub #1144 part b): a loop whose s32 index is compared with a `number` runs a copy
// comparing integers only when that says the same for every index; NaN, infinities and bounds past the s32
// range keep the original loop. @noinline keeps every bound a run-time value, in every model.

@noinline function below(a: number[], n: number) {
    let count = 0;
    for (let i = 0; i < n; i++) {
        a[i] = i + 1;
        count++;
    }

    return count;
}

@noinline function upTo(a: number[], n: number) {
    let count = 0;
    for (let i = 0; i <= n; i++) {
        a[i] = i + 1;
        count++;
    }

    return count;
}

@noinline function downAbove(a: number[], n: number) {
    let count = 0;
    for (let i = 5; i > n; i--) {
        a[i] = i * 10;
        count++;
    }

    return count;
}

@noinline function downTo(a: number[], n: number) {
    let count = 0;
    for (let i = 5; i >= n; i--) {
        a[i] = i * 10;
        count++;
    }

    return count;
}

// `n - 1` is a number: the index is a double, not an s32
@noinline function numberIndexDown(n: number) {
    let sum: number = 0;
    for (let i = n - 1; i >= 0; i--) {
        sum += i;
    }

    return sum;
}

// near the top of the s32 range: past it the loop stops at a count
@noinline function nearTop(n: number) {
    let count = 0;
    let last = 0;
    for (let i = 2147483640; i < n; i++) {
        last = i;
        count++;
        if (count == 20) {
            break;
        }
    }

    return count * 10000 + (last - 2147483640);
}

// an s32 index near the top of its range: the integer copy's step must not wrap; past the top the original
// loop runs
@noinline function nearTopInt(n: number): number {
    let count = 0;
    let last: number = 0;
    for (let i: int = 2147483000; i < n; i++) {
        last = i;
        count++;
        if (count == 1000) {
            break;
        }
    }

    return count * 1e10 + last;
}

function main() {
    assert(nearTopInt(2147483646.5) == 6472147483646, "s32 index, bound under the top: 647 iterations");
    // past the top the s32 index wraps, as it did before integer bounds: 1000 iterations, the last INT_MIN + 351
    assert(nearTopInt(2147483647.5) == 9997852516703, "s32 index, bound past the top");
    assert(nearTopInt(1e300) == 9997852516703, "s32 index, bound far past the top");
    assert(nearTopInt(2147483000) == 0, "s32 index, bound at the start: none");
    const a: number[] = [0, 0, 0, 0, 0, 0];
    assert(below(a, 2.5) == 3 && a[0] == 1 && a[2] == 3 && a[3] == 0, "i < 2.5: 3 iterations");
    assert(below(a, 0) == 0, "i < 0: none");
    assert(below(a, -3.5) == 0, "i < -3.5: none");
    assert(below(a, NaN) == 0, "i < NaN: none");
    assert(below(a, -Infinity) == 0, "i < -Infinity: none");
    assert(below(a, 6) == 6 && a[5] == 6, "i < 6: 6 iterations");

    const g: number[] = [];
    assert(below(g, 9.25) == 10 && g.length == 10 && g[9] == 10, "i < 9.25 grows the array");

    const b: number[] = [0, 0, 0, 0, 0, 0];
    assert(upTo(b, 2.5) == 3 && b[2] == 3 && b[3] == 0, "i <= 2.5: 3 iterations");
    assert(upTo(b, 3) == 4 && b[3] == 4, "i <= 3: 4 iterations");
    assert(upTo(b, NaN) == 0, "i <= NaN: none");
    assert(upTo(b, -Infinity) == 0, "i <= -Infinity: none");
    assert(upTo(b, -1e20) == 0, "i <= -1e20: none");

    const c: number[] = [0, 0, 0, 0, 0, 0];
    assert(downAbove(c, 1.5) == 4 && c[5] == 50 && c[2] == 20 && c[1] == 0, "i > 1.5 from 5: 4 iterations");
    assert(downAbove(c, NaN) == 0, "i > NaN: none");
    assert(downAbove(c, Infinity) == 0, "i > Infinity: none");
    assert(downTo(c, 1.5) == 4, "i >= 1.5 from 5: 4 iterations");
    assert(downTo(c, 1) == 5 && c[1] == 10, "i >= 1 from 5: 5 iterations");
    assert(downTo(c, 1e20) == 0, "i >= 1e20: none");

    assert(numberIndexDown(4.5) == 8, "number index from 3.5 down: 3.5 + 2.5 + 1.5 + 0.5");

    assert(nearTop(2147483646.5) == 70006, "bound just under the s32 top: 7 iterations");
    // what these printed before integer bounds: 20 iterations, the last index 19 past the start
    assert(nearTop(2147483647.5) == 200019, "bound past the s32 top");
    assert(nearTop(2147483648 + 5) == 200019, "bound further past the s32 top");

    print("done.");
}
