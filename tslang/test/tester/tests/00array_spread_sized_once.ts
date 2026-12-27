// An array literal with a spread (`[...a, x]`) takes the room for all its elements at once (#2591): the spread's
// elements took a block of their length, and the element after them another one of twice that.
export function appended(a: number[], x: number): number[] { return [...a, x]; }
// of a length known here: that there is one block shows (of any other length the growth stays in the code, not reached)
export function ofFive(x: number): number[] { const a: number[] = []; a.length = 5; a[4] = x; return [...a, x, 2.5]; }
export function between(a: number[], b: number[]): number[] { return [1, ...a, 2, 3, ...b, 4]; }

function digits(n: int): string[] { const r: string[] = []; for (let i = 0; i < n; i++) r.push("d" + i); return r; }
function* upTo(n: int) { for (let i = 0; i < n; i++) yield i; }

function numbers() {
    for (let n = 0; n < 20; n++) {
        const a: number[] = [];
        for (let i = 0; i < n; i++) a.push(i + 0.5);
        const b = appended(a, -1);
        assert(b.length == n + 1 && b[n] == -1 && a.length == n, "appended");
        for (let i = 0; i < n; i++) assert(b[i] == i + 0.5, "appended, element");
        // it still grows, and what it grows by reads as nothing
        b.push(7);
        assert(b.length == n + 2 && b[n + 1] == 7 && b[n] == -1, "appended, then pushed");
        b.length = n + 9;
        assert(b[n + 2] == 0 && b[n + 8] == 0, "appended, then longer");

        const c = between(a, b);
        assert(c.length == n + (n + 9) + 4, "between");
        assert(c[0] == 1 && c[n + 1] == 2 && c[n + 2] == 3 && c[c.length - 1] == 4, "between, ends");
        assert(n == 0 || c[1] == 0.5 && c[n] == n - 0.5 && c[n + 3] == 0.5, "between, spread");
        assert(c[n + 3 + n] == -1 && c[n + 3 + n + 1] == 7, "between, second spread");
    }
}

function known() {
    const f = ofFive(3);
    assert(f.length == 7 && f[0] == 0 && f[4] == 3 && f[5] == 3 && f[6] == 2.5, "of a known length");
}

function texts() {
    const none = digits(0);
    const one = [...none, "x" + 1];
    assert(one.length == 1 && one[0] == "x1", "texts, one");
    const a = digits(9);
    for (let round = 0; round < 50; round++) {
        const again = ["<" + round, ...a, "|", ...a, ">" + round];
        assert(again.length == 21 && again[0] == "<" + round && again[20] == ">" + round, "texts, each round");
    }
    const kept = ["<" + 49, ...a, "|", ...a, ">" + 49];
    assert(kept.length == 21 && kept[0] == "<49" && kept[1] == "d0" && kept[9] == "d8", "texts");
    assert(kept[10] == "|" && kept[11] == "d0" && kept[19] == "d8" && kept[20] == ">49", "texts, second");
    assert(a.length == 9 && a[8] == "d8", "texts, source");
    kept.pop();
    kept.push("again" + 1);
    assert(kept[20] == "again1" && kept[19] == "d8", "texts, pushed");
}

// what gives no length: as many as it gives, before and after what does
function unknownLengths() {
    const a = [10, 20, 30];
    const g = [...a, ...upTo(12), 5];
    assert(g.length == 16 && g[2] == 30 && g[3] == 0 && g[14] == 11 && g[15] == 5, "iterator between");
    const h = [...upTo(3), ...a, ...upTo(2)];
    assert(h.length == 8 && h[2] == 2 && h[3] == 10 && h[5] == 30 && h[7] == 1, "iterator first");
    const pair: [number, number] = [7, 8];
    const p = [...a, ...pair, 9];
    assert(p.length == 6 && p[3] == 7 && p[4] == 8 && p[5] == 9, "tuple");
}

numbers();
known();
texts();
unknownLengths();
print("done.");
