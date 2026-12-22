// Bugs #2268-#2282, those that -mm=own refuses (closures in object literals, an `any` read by key): each line is what
// Node prints

interface Shape { area(): number }
class Square implements Shape {
    area() { return 4; }
    toString() { return "Square"; }
}

type Action = { t: "add"; l: string } | { t: "rename"; n: string };
const step = (s: number, p: Action): number => p.t === "add" ? s + p.l.length : s * 2;
const size = (p: Action): number => p.t === "add" ? p.l.length : 9;

const handlers = { a: (u: string) => u.length, b: (u: string, x?: number) => u.length + (x ?? 10) };
const call = (m: keyof typeof handlers, u: string) => handlers[m](u);

const log = (...m: unknown[]) => console.log(...m);

async function rejected() {
    try {
        await Promise.all([Promise.reject(new Error("boom"))]);
    } catch (e: any) {
        console.log(e.message);
    }
}

type Fn = (n: number) => number;
const doubled: Fn | [Fn, string] = n => n * 2;
const maybe: Fn | undefined = n => n * 3;
const take = (f: Fn | string) => typeof f == "string" ? 0 : f(4);

class Holder {
    constructor(public entries: [string, Fn | string][]) {}
}

function main() {
    // #2268
    const s: Shape = new Square();
    console.log(`${s}`, String(s), "" + s, [s].join());

    // #2271
    const o = { a: { x: "1" }, b: {} };
    const k = "a" as "a" | "b";
    const r = o[k] as Record<string, string>;
    console.log(r["x"], r["y"]);

    // #2277
    const actions = [{ t: "add" as const, l: "yy" }, { t: "rename" as const, n: "b" }];
    console.log(actions.reduce(step, 1), actions.map(size));

    // #2279
    console.log(call("a", "xyz"), call("b", "xyz"));

    // #2281
    log(1, "a", { z: 1 }, [2]);
    const xs: any[] = [{ z: 1 }, [2], "s"];
    console.log(...xs);
    const u: unknown = { z: 1 };
    console.log(u);

    // #2282
    const money = { n: 1, valueOf() { return this.n * 10; } };
    console.log(+money, money + 1, money > 5, money * 2, money == 10, money + "x");

    // #2283
    const byName = new Map<string, Fn | [Fn, string]>([["sq", n => n * n], ["neg", [n => -n, "g"]]]);
    byName.set("inc", n => n + 1);
    console.log(byName.size, take(n => n / 2), take("s"), maybe!(3), Array.isArray(doubled));
    for (const [name, f] of new Holder([["a", n => n * 2], ["b", "text"]]).entries) {
        console.log(name, typeof f == "string" ? f : f(1.5));
    }

    // #2273
    rejected().then(() => console.log("done."));
}
