// loops that store at a step, from a start that is a product: the same elements whichever way they are made (#2770)
function sieve(n: number): number {
    const s: boolean[] = []; for (let i = 0; i < n; i++) s.push(true);
    let c = 0;
    for (let k = 2; k < n; k++) { if (!s[k]) continue; c++; for (let j = k * k; j < n; j += k) s[j] = false; }
    return c;
}
assert(sieve(2) == 0 && sieve(3) == 1 && sieve(100) == 25 && sieve(5000) == 669);

function marks(n: number, from: number, step: number): number {
    const a: number[] = []; for (let i = 0; i < n; i++) a.push(0);
    for (let j = from; j < n; j += step) a[j] = j;
    let sum: number = 0; for (let i = 0; i < n; i++) sum += a[i] * (i % 7 + 1);
    let want: number = 0; for (let i = 0; i < n; i++) if (i >= from && (i - from) % step == 0) want += i * (i % 7 + 1);
    return sum - want;
}
for (let step = 1; step < 9; step++) for (let from = 0; from < 5; from++) for (let n = 1; n < 70; n += 17) assert(marks(n, from, step) == 0);

function added(n: number, step: number): number {
    const a: number[] = []; for (let i = 0; i < n; i++) a.push(i);
    for (let j = step * step; j < n; j += step) { a[j] += 0.5; if (j + 1 < n) a[j + 1] *= 2; }
    let sum: number = 0; for (let i = 0; i < n; i++) sum += a[i];
    return sum;
}
// 4, 6 and 8 get a half, 5, 7 and 9 are doubled
assert(added(10, 2) == 45 + 1.5 + 21);
assert(added(4, 2) == 6 && added(5, 2) == 10.5);
print("done.");
