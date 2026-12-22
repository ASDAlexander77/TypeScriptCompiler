// Objects held in an `any`, as Node has them (hunt 18): entries and values, a spread, the rest of a pattern, printing,
// the length of a tuple (#2232, #2236-#2238, #2240); a generator going on to another of its class (#2226). Not under -mm=own, which refuses reading the members of an `any`
class Tree {
    constructor(public v: number, public l?: Tree) { }
    *[Symbol.iterator](): Generator<number> { if (this.l) yield* this.l; yield this.v; }
}

// #2234: an array of functions given to a generic call, taking an object apart
type Step<T> = (c: { data: T; next: () => void }) => void;
const run = <T>(d: T, hs: Step<T>[]) => { for (const h of hs) h({ data: d, next: () => { } }); };

// #2235: `P | P[]`, each element with other optional members
interface Plugin { name: string; setup?(n: string[]): void; order?: number }

function calls() {
    run(1, [({ data, next }) => { next(); console.log(data); }, ({ data }) => console.log("2", data)]);
    const l: string[] = [];
    const use = (p: Plugin | Plugin[]) => { for (const x of Array.isArray(p) ? p : [p]) x.setup?.(l); };
    use({ name: "a", setup(n) { n.push(this.name); }, order: 2 });
    use([{ name: "b" }, { name: "c", setup: n => { n.push("c!"); } }]);
    console.log(l);
}

function reads() {
    const o: any = { a: 1, b: [1, { c: 2 }], f: null };
    for (const [k, v] of Object.entries(o)) console.log(k, v);
    console.log(Object.values(o).length);
    const cp = { ...o, z: 1 };
    console.log(cp.b[1].c, Object.keys(cp));
    const p: any = { a: 1, b: 2 };
    const { a, ...rest } = p;
    console.log(a, rest);
}

function prints() {
    const p = JSON.parse("{\"a\":1}");
    console.log(p);
    console.log([p]);
    const r: Record<string, number> = { a: 1 };
    const t: any = r;
    console.log(t);
    const pair: [number, string] = [1, "x"];
    const b: any = pair;
    console.log(b.length);
}

function main() {
    calls();
    reads();
    prints();
    console.log([...new Tree(2, new Tree(1))]);
    console.log("done.");
}
