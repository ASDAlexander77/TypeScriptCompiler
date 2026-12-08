// Loop-splitting guard (GitHub #1144 part b, review): loops whose exits are not the usual `i < n` latch.
//  - fillUntil: a `!=` latch whose exit count wraps the index, with an earlier `break` that ends the loop first.
//    The array must still grow past its end.
//  - roundWhileAtLeast / roundWhileAtMost: do-while loops that go round on `i >= n` / `i <= n` (LLVM turns such
//    latches into "leave on <" / "leave on >"), with an s32 index that wraps past its range.
//  - upToTop / downToBottom: `i <= n` / `i >= n` for loops whose bound is at or past the end of the index's
//    range: the index wraps and goes on, and only the break ends the loop.

@noinline function fillUntil(a: number[], n: int) {
    for (let i = 0; i != n; i++) {
        if (i >= 1000) {
            break;
        }

        a[i] = 1;
    }
}

@noinline function roundWhileAtLeast(n: number): int {
    let i: int = 2147483646;
    let count: int = 0;
    do {
        count++;
        i++;
    } while (i >= n);

    return count;
}

@noinline function roundWhileAtMost(n: number): int {
    let i: int = -2147483647;
    let count: int = 0;
    do {
        count++;
        i--;
    } while (i <= n);

    return count;
}

// `i <= n` and `i >= n` for loops, fractional bounds
@noinline function upToCount(a: number[], n: number): int {
    let count: int = 0;
    for (let i = 0; i <= n; i++) {
        a[i] = i;
        count++;
    }

    return count;
}

@noinline function downToCount(a: number[], n: number): int {
    let count: int = 0;
    for (let i = 4; i >= n; i--) {
        a[i] = i;
        count++;
    }

    return count;
}

// a bound at INT_MAX or past it: `i <= n` holds for every s32 i
@noinline function upToTop(n: number): int {
    let count: int = 0;
    for (let i: int = 2147483645; i <= n; i++) {
        count++;
        if (count >= 10) {
            break;
        }
    }

    return count;
}

@noinline function downToBottom(n: number): int {
    let count: int = 0;
    for (let i: int = -2147483646; i >= n; i--) {
        count++;
        if (count >= 10) {
            break;
        }
    }

    return count;
}

function main() {
    const a: number[] = [0, 0, 0, 0, 0];
    fillUntil(a, -1);
    assert(a.length == 1000 && a[999] == 1 && a[5] == 1, "fillUntil grows the array to 1000");

    const b: number[] = [0, 0];
    fillUntil(b, 7);
    assert(b.length == 7 && b[6] == 1, "fillUntil stops at n");

    // INT_MAX goes round, then the index wraps to INT_MIN and the loop ends
    assert(roundWhileAtLeast(2147483646.5) == 2, "do-while i >= n near the top");
    assert(roundWhileAtLeast(1e300) == 1, "do-while i >= n, bound past the top");
    assert(roundWhileAtMost(-2147483647.5) == 2, "do-while i <= n near the bottom");

    const c: number[] = [0, 0, 0, 0, 0, 0];
    assert(upToCount(c, 2.5) == 3 && c[2] == 2 && c[3] == 0, "i <= 2.5: 3 iterations");
    assert(upToCount(c, -0.5) == 0, "i <= -0.5: none");
    // the last index at the array's end: one element more; one before it: none
    const atEnd: number[] = [0, 0, 0, 0];
    assert(upToCount(atEnd, 4) == 5 && atEnd.length == 5 && atEnd[4] == 4 && atEnd[3] == 3, "i <= length: grows by one");
    const beforeEnd: number[] = [0, 0, 0, 0];
    assert(upToCount(beforeEnd, 3.9) == 4 && beforeEnd.length == 4 && beforeEnd[3] == 3, "i <= length - 0.1: no growth");
    assert(downToCount(c, 1.5) == 3 && c[2] == 2, "i >= 1.5 from 4: 3 iterations");
    assert(downToCount(c, NaN) == 0, "i >= NaN: none");
    assert(upToTop(2147483646.5) == 2, "i <= n below INT_MAX: 2 iterations");
    assert(upToTop(2147483647) == 10, "i <= INT_MAX: the index wraps, the break ends it");
    assert(upToTop(1e300) == 10, "i <= n past INT_MAX: the index wraps, the break ends it");
    assert(downToBottom(-2147483647.5) == 2, "i >= n above INT_MIN: 2 iterations");
    assert(downToBottom(-2147483648) == 10, "i >= INT_MIN: the index wraps, the break ends it");

    print("done.");
}
