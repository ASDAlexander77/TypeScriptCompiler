// What JSON.parse and other values of type any are given to: a Record<string, unknown>, a type or null, arrays of objects of
// another layout; and objects with a null field, whose type is what the variable is given to (#2810)

interface User { name: string; age: number | null; tags?: string[] }
type Shape = { kind: "circle"; r: number } | { kind: "rect"; w: number; h: number };

function unknowns() {
    const r: Record<string, unknown> = JSON.parse(`{"a":1,"b":"x","c":[1,2],"d":null}`);
    console.log(Object.keys(r).join(), r["b"], r["d"] === null, Array.isArray(r["c"]));
    const m: { [k: string]: unknown } = JSON.parse(`{"p":{"q":2}}`);
    console.log(JSON.stringify(m));
}

function nullable() {
    const u: User | null = JSON.parse(`{"name":"ann","age":null}`);
    console.log(u!.name, u!.age === null, u!.tags === undefined);
    const none: User | null = JSON.parse("null");
    console.log(none === null, none?.name);
    const us: User[] = JSON.parse(`[{"name":"b","age":3,"tags":["x","y"]},{"name":"c","age":null}]`);
    console.log(us.length, us[0].tags!.join("+"), us[0].age! + 1, us[1].age);
    const n: number | null = JSON.parse("null");
    console.log(n, n ?? 7);
    const xs: (number | null)[] = JSON.parse("[1,null,3]");
    console.log(xs.map(x => x === null ? "none" : x + 1).join());
}

function shapes(sizes: (number | undefined)[]) {
    const out: Shape[] = [];
    for (const s of sizes) {
        if (!s) continue;
        out.push({ kind: "circle", r: s });
        out.push({ kind: "rect", w: s, h: s + 1 });
    }
    const area = (s: Shape) => s.kind === "circle" ? s.r : s.w * s.h;
    console.log(out.map(s => s.kind).join(), out.map(area).join());
}

class Cache {
    private items = new Map<string, { value: string | null; hits: number }>();
    get(k: string) {
        const known = this.items.get(k);
        if (known) {
            known.hits++;
            return known;
        }
        const made = { value: null, hits: 0 };
        this.items.set(k, made);
        return made;
    }
    text() { return [...this.items].map(([k, v]) => `${k}=${v.value}:${v.hits}`).join(); }
}

function nullFields() {
    const c = new Cache();
    c.get("a");
    c.get("a").value = "one";
    c.get("b");
    console.log(c.text());
    const state = { user: null, count: 0 };
    const login = (s: { user: string | null; count: number }) => { s.user = "bob"; s.count++; };
    login(state);
    console.log(state.user, state.count, JSON.stringify(state));
}

function words(active: boolean, big: boolean, n: number) {
    const cls = ["btn", active && "active", big && "big", n && "n" + n].filter(Boolean).join(" ");
    console.log(cls);
}

unknowns();
nullable();
shapes([2, undefined, 3]);
nullFields();
words(true, false, 0);
words(false, true, 4);
console.log((([a, ...r]) => a + "|" + r.join())(["x", "y", "z"]));
console.log("done.");
