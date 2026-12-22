// #2157, #2158, #2159, #2164, #2165, #2173: what a union's member keeps, arrays asserted, tuples of rest parameters, return()
// of an async generator, enums of strings printed, a recursive type reduced and written as JSON
type Tok = { t: "num"; v: number } | { t: "op"; v: string } | { t: "(" } | { t: ")" };

function tokens(): Tok[] {
    const out: Tok[] = [];
    out.push({ t: "(" });
    out.push({ t: "num", v: 2 });
    out.push({ t: "op", v: "+" });
    out.push({ t: ")" });
    return out;
}

type State = "idle" | "run" | "stop";
const next = { idle: ["run"], run: ["stop", "idle"], stop: [] } as const;
class Machine {
    state: State = "idle";
    ok(s: State) { return (next[this.state] as readonly State[]).includes(s); }
}

const tuple = <T extends unknown[]>(...a: T): T => a;
function tupleOf<T extends unknown[]>(...a: T): T { return a; }

enum Dir { Up = "UP", Down = "DOWN" }

type Json = string | number | boolean | null | Json[] | { [k: string]: Json };
const walk = (j: Json): number => {
    if (j === null) return 0;
    if (Array.isArray(j)) return j.reduce<number>((s, x) => s + walk(x), 0);
    if (typeof j === "object") return Object.values(j).reduce<number>((s, x) => s + walk(x), 0);
    return typeof j === "number" ? j : 1;
};

async function* ticks(n: number) {
    try {
        for (let i = 0; i < n; i++) yield i;
    } finally {
        console.log("cleanup");
    }
}

async function stopped() {
    const g = ticks(5);
    console.log((await g.next()).value);
    await g.return(undefined);
    console.log((await g.next()).done);
}

function main() {
    for (const p of tokens()) console.log(p.t, p.t === "num" ? p.v + 1 : p.t === "op" ? p.v : "-");
    console.log(tokens());
    console.log(new Machine().ok("run"), new Machine().ok("stop"));
    const tt = tuple(1, "a", true);
    console.log(tt[1].toUpperCase(), tt.length);
    const [n, s, b] = tupleOf(5, "five", true);
    console.log(n + 1, s.toUpperCase(), !b);
    const same = tupleOf("p", "q");
    console.log(same[0].length, same);
    console.log(Object.values(Dir), [Dir.Up], { d: Dir.Up });
    const letters: ("a" | "b")[] = ["a", "b"];
    console.log(letters);
    const j: Json = { a: [1, 2, { b: "x" }], c: null, d: true };
    console.log(walk(j), JSON.stringify(j));
    stopped().then(() => console.log("done."));
}
