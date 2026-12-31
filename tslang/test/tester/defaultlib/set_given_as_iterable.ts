// #2854: a Set, a Map's keys and values, an array and a string given to an Iterable<T> parameter, under -mm=own too
function total(it: Iterable<number>): number { let s = 0; for (const x of it) s += x; return s; }
function joined(it: Iterable<string>): string { let s = ""; for (const x of it) s += x + "."; return s; }
function first(it: Iterable<number>): number { for (const x of it) return x; return -1; }

function main() {
    const set = new Set<number>([3, 4]);
    assert(total(set) == 7);
    assert(total(set) == 7);
    assert(first(set) == 3);
    set.add(5);
    assert(total(set) == 12);
    assert(total([1, 2]) == 3);
    const m = new Map<string, number>([["k" + 1, 10], ["k" + 2, 20]]);
    assert(total(m.values()) == 30);
    assert(joined(m.keys()) == "k1.k2.");
    assert(joined(new Set<string>(["a" + 1, "b"])) == "a1.b.");
    assert(joined("xyz") == "x.y.z.");
    let n = 0;
    for (let i = 0; i < 200; i++) n += total(new Set<number>([i, i + 1]));
    assert(n == 40000);
    print("done.");
}

main();
