// The elements of an array of numbers are in memory the collector does not read (#2452), which is not cleared: every new
// element is 0 all the same. What holds a pointer stays in memory it reads. An empty array has no memory for elements.
type Pair = { n: number, s: string };
class Item { k: int; constructor(k: int) { this.k = k; } }

function zeros(n: int) {
    // memory used before, not cleared since
    for (let r = 0; r < 20; r++) { const used: number[] = []; for (let i = 0; i < n; i++) used.push(7 + i); assert(used[n - 1] == 6 + n); }
    const a = new Array<number>(n);
    for (let i = 0; i < n; i++) assert(a[i] == 0);
    const b: number[] = [1];
    b.length = n;
    assert(b[0] == 1);
    for (let i = 1; i < n; i++) assert(b[i] == 0);
    b.length = 2; b.length = n;
    for (let i = 1; i < n; i++) assert(b[i] == 0);
    const flags = new Array<boolean>(n);
    for (let i = 0; i < n; i++) assert(flags[i] == false);
}

function churn() { let t = 0; for (let i = 0; i < 200000; i++) { const x = new Item(i); const s = "k" + i; t += x.k + s.length; } return t; }

// alive through collections, by an array alone
function kept() {
    const pairs: Pair[] = []; const items: Item[] = []; const texts: string[] = []; const nested: number[][] = [];
    const tuples: [number, string][] = [];
    for (let i = 0; i < 300; i++) {
        pairs.push({ n: i, s: "p" + i }); items.push(new Item(i)); texts.push("t" + i); nested.push([i, i + 1]); tuples.push([i, "u" + i]);
    }
    churn();
    for (let i = 0; i < 300; i++) {
        assert(pairs[i].n == i && pairs[i].s == "p" + i && items[i].k == i && texts[i] == "t" + i);
        assert(nested[i][1] == i + 1 && tuples[i][0] == i && tuples[i][1] == "u" + i);
    }
}

function changes() {
    const e: number[] = [];
    assert(e.length == 0 && e.pop() === undefined);
    for (const x of e) assert(false);
    e.push(1.5); e.push(2.5); e.unshift(0.5);
    assert(e.length == 3 && e[0] == 0.5 && e[2] == 2.5);
    const copy = [...e, 4];
    assert(copy.length == 4 && copy[3] == 4);
    const gone = copy.splice(1, 2);
    assert(gone.length == 2 && gone[1] == 2.5 && copy.length == 2 && copy[1] == 4);
    const none: number[] = []; const also = [...none, ...none];
    assert(also.length == 0);
    also.push(3);
    assert(also[0] == 3 && none.length == 0);
    const ints: int[] = []; for (let i = 0; i < 100; i++) ints.push(i); assert(ints[99] == 99);
    const bytes: u8[] = []; for (let i = 0; i < 100; i++) bytes.push(<u8>i); assert(bytes[99] == 99);
    const strings: string[] = []; strings.push("a"); assert(strings[0] == "a");
    const inner: number[][] = [[], [1], []]; inner[0].push(5); assert(inner[0][0] == 5 && inner[2].length == 0);
}

function main() { zeros(5); zeros(1000); kept(); changes(); print("done."); }

main();
