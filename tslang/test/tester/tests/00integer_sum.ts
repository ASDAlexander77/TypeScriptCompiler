// A sum of a `number` that is whole and an int, made an int again, is worked out as an integer (#2444, #2448): the same
// value, also past an int's range
function wide(n: int): number { return n; }
function sum(count: int, n: int): int { let c = count; c += wide(n); return c; }
function less(count: int, n: int): int { let c = count; c -= wide(n); return c; }
function hash(h: int, n: int): int { return (h * 31 + wide(n)) & 0xffffff; }

const max = 2147483647;
const min = -2147483648;
assert(sum(1, 2) == 3 && sum(-5, 3) == -2 && sum(0, 0) == 0);
assert(sum(max, 0) == max && sum(max, min) == -1);
assert(sum(max, 1) == min && sum(max, max) == -2 && sum(min, -1) == max);
assert(less(1, 2) == -1 && less(min, 1) == max && less(0, min) == min);

let h = 7;
let expected = 7;
for (let i = 0; i < 1000; i++) {
    h = hash(h, i & 255);
    expected = expected * 31;
    expected = expected + (i & 255);
    expected = expected & 0xffffff;
    assert(h == expected);
}

// the sum itself read as a number too, and one that is not whole
function both(a: int, b: int): number { const s = wide(a) + wide(b); return s + (s | 0); }
assert(both(max, 1) == 0 && both(2, 3) == 10);
function part(a: int, b: number): int { return (a + b) | 0; }
assert(part(1, 2.75) == 3 && part(-1, -2.75) == -3 && part(1, 1e30) == 0 && part(1, 1 / 0) == 0);

print("done.");
