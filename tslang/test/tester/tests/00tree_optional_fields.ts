// A tree whose branches are optional fields, `l?: T`, refilled by a recursive call (#2867)
type T = { v: number; l?: T; r?: T };

interface Named {
    name: string;
    next?: Named;
    say?: (x: number) => number;
}

function insert(t: T | undefined, v: number): T {
    if (!t) return { v };
    if (v < t.v) t.l = insert(t.l, v);
    else t.r = insert(t.r, v);
    return t;
}

function sum(t?: T): number {
    return t ? sum(t.l) + t.v + sum(t.r) : 0;
}

function depth(t: T | undefined): number {
    if (!t) return 0;
    const l = depth(t.l);
    const r = depth(t.r);
    return 1 + (l > r ? l : r);
}

function append(n: Named | undefined, name: string): Named {
    if (!n) return { name, say: (x: number) => x + 1 };
    n.next = append(n.next, name);
    return n;
}

function main() {
    for (let round = 0; round < 3; round++) {
        let t: T | undefined = undefined;
        for (const v of [5, 2, 8, 1, 9, 3, 7]) t = insert(t, v);
        assert(sum(t) == 35);
        assert(depth(t) == 3);
        assert(t!.l!.r!.v == 3 && t!.r!.l!.v == 7 && t!.l!.l!.l === undefined);

        let n = append(undefined, "a");
        n = append(n, "b");
        n = append(n, "c");
        assert(n.next!.next!.name == "c" && n.next!.next!.next === undefined);
        assert(n.next!.say!(4) == 5);
    }

    print("done.");
}
