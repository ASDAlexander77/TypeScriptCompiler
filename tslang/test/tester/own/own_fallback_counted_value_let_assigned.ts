// -mm=own --own-fallback=count: `k = k7` moves `k7` inside a loop it was made outside, so `k7` is counted, and `k`, a
// `let` that owns the `new K()` it was declared with, holds `k7` too. `const n = k.arr[0]` reads `k7`'s element, and
// `k7.swapIn()` frees it: the read is held across the call, as the same read through `k7` is. It was taken for a read
// of the `let`'s own value alone and read freed memory (mm_fuzz --classes --own-fallback 760009). Refused without the
// flag.
class N { x: number; constructor(x: number) { this.x = x; } }
class K {
    arr: N[] = [new N(3)];
    swapIn(): this {
        this.arr = [new N(4)];
        const junk: N[] = [];
        for (let i = 0; i < 64; i++) { junk.push(new N(777)); }
        return this;
    }
}

function main() {
    let s: number = 0;
    const k7 = new K();
    for (let i = 0; i < 3; i++) {
        let k: K = new K();
        k = k7;
        const n = k.arr[0];
        k7.swapIn();
        s += n.x;
    }

    assert(s == 3 + 4 + 4, "the elements read before swapIn");
    assert(k7.arr[0].x == 4, "k7 is still whole");
    print("done.");
}
