// Bugs #2264-#2282, those that -mm=own compiles too: each line is what Node prints

enum Dir { North = "north", South = "south" }

const pair = [1, "a", true] as const;
type Item = (typeof pair)[number];

function joined(r: string[] | number[]) {
    for (const e of r) console.log(e);
    return r.join("+");
}

function initials([head, ...tail]: string) {
    return head.toUpperCase() + tail.join("");
}

function total(it: Iterable<number>) {
    let s = 0;
    for (const x of it) s += x;
    return s;
}

function main() {
    // #2264
    console.log(joined(["x", "y"]), joined([1, 2]));

    // #2267
    const list = { *[Symbol.iterator]() { yield 1; yield 2; } };
    console.log(total(list));

    // #2269
    const names = Object.keys(Dir) as (keyof typeof Dir)[];
    console.log(names.map(k => Dir[k].length));
    for (const k of names) console.log(Dir[k]);

    // #2272
    const box = { a: 1, get b() { return this.a * 2; }, c: 3 };
    const { c, ...others } = box;
    console.log(others, c);

    // #2274
    const second: Item = "a";
    console.log(second);

    // #2275
    const d: Record<string, unknown> = { n: 3 };
    console.log(String(d["n"] ?? ""), String(d["q"] ?? "none"));

    // #2278
    const [h, ...t] = "hello";
    console.log(h, t, initials("word"));

    // #2280
    const counts: { n: number; [k: string]: number } = { n: 1, z: 2 };
    counts.q = 5;
    console.log(counts.n, counts["z"], Object.keys(counts));

    // #2281
    const xs = [1, 2];
    console.log(...xs, ...["s"]);

    console.log("done.");
}
