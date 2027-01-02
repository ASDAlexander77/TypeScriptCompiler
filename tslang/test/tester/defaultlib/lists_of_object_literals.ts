// Lists of object literals with fields some lack, and lists given for lists of smaller objects, with the library (#3113-#3115)
type P = { k: string; n?: number };
type Emp = { name: string; pay: number; tags: string[] };

function rows(n: number) {
    return [{ id: n, name: "n" + n }, { id: n + 0.5, tag: "t" }, { id: 3, name: "z", size: 4 }];
}

function missing() {
    for (const x of rows(1)) {
        const s = x.name ? x.name.length : x.tag?.toUpperCase() ?? "?";
        console.log(x.id, s, x.size ?? "none", "size" in x, Object.keys(x).join());
    }
    const big = rows(2).filter((x) => x.size !== undefined);
    console.log(big.length, big[0].size, JSON.stringify(rows(2)));
    const xs = [{ a: 1, f: () => 5 }, { a: 2, g: (x: number) => x * 2 }, { a: 3, d: new Date(0), m: new Map([["a", 1]]) }];
    for (const x of xs) console.log(x.a, x.f?.(), x.g?.(4), x.d?.getTime(), x.m?.size);
    const o = { list: [{ x: 1, y: 2 }, { x: 3, z: "q" }] };
    o.list[1].y = 9;
    o.list.push({ x: 7, y: 8 });
    console.log(o.list.length, o.list[1].y, o.list[2].z, o.list[2]);
}

function byName<T extends { name: string }>(list: T[]) {
    return [...list].sort((a, b) => (a.name < b.name ? -1 : 1));
}

function fewer() {
    const es: Emp[] = [{ name: "b", pay: 2, tags: ["x"] }, { name: "a", pay: 1, tags: [] }];
    console.log(byName(es).map((e) => e.pay).join());
    const names: { name: string }[] = es;
    names[0].name = "zz";
    console.log(es[0].name, names.map((x) => x.name).join(), names.length);
    const xs = [{ k: "a", go: 1 }, { k: "b", go: 2 }];
    const ys: P[] = xs;
    console.log(ys.map((y) => y.k + y.n).join());
    const held = new Map<string, { k: string }[]>();
    held.set("a", xs);
    console.log(held.get("a")!.length, held.get("a")![1].k);
}

missing();
fewer();
console.log("done.");
