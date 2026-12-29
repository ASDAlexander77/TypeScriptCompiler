// A closure made in a generator's loop has its own turn's variable, and keeps it when the generator is gone (#2682)
function* closures(k: number) {
    const fs: (() => number)[] = [];
    if (k == 1) for (let i = 0; i < 3; i++) { const d = i * 10; yield d; fs.push(() => d); }
    if (k == 2) for (const x of [4, 5, 6]) { fs.push(() => x); }
    if (k == 3) for (let i = 0; i < 3; i++) { yield i; fs.push(() => i); }
    if (k == 4) for (const [a, b] of [[1, 2], [3, 4]]) { yield a; fs.push(() => a * 10 + b); }
    if (k == 5) for (let i = 0; i < 2; i++) for (let j = 5; j < 7; j++) { yield j; fs.push(() => i * 10 + j); }
    if (k == 6) {
        let n = 0;
        const add = (x: number) => { n += x; return n; };
        yield add(2);
        n++;
        yield add(3);
        const down = (x: number): number => x == 0 ? 0 : 1 + down(x - 1);
        yield down(4);
    }
    let r = 0;
    for (const g of fs) r = r * 100 + g();
    yield r;
}

function* texts(n: number) {
    for (let i = 0; i < n; i++) {
        const x = "text " + i;
        yield () => x + "!";
    }

    const items = ["q" + n, "w"];
    yield () => items[0] + "," + items[1];
}

function kept(): string {
    const fs: (() => string)[] = [];
    for (const f of texts(3)) fs.push(f);
    let r = "";
    for (const f of fs) r += f() + ";";
    return r;
}

function main() {
    const expected = ["0,10,20,1020,", "40506,", "0,1,2,102,", "1,3,1234,", "5,6,5,6,5061516,", "2,6,4,0,"];
    for (let k = 1; k < 7; k++) {
        let s = "";
        for (const v of closures(k)) s += v + ",";
        assert(s == expected[k - 1], "closures");
    }

    for (let i = 0; i < 3; i++) assert(kept() == "text 0!;text 1!;text 2!;q3,w;", "kept");

    print("done.");
}

main();
