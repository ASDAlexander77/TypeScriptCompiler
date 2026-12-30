// A function whose rest parameter is a tuple given as one of a rest array (#2745)
let got = "";
function put(text: string) { got += text + ";"; }

type F = (...a: any[]) => void;
type Events = { add: [string, number]; done: []; move: [{ x: number }, number[]] };

function on<K extends keyof Events>(k: K, f: (...a: Events[K]) => void): F { return f as F; }
function pair(f: (...a: [number, number]) => number): (...a: number[]) => number { return f; }
function lead(f: (first: string, ...a: [number]) => void): (first: string, ...a: any[]) => void { return f; }

function main() {
    on("add", (n, q) => put(`${n} ${q + 1}`))("x", 2);
    on("done", () => put(`${"none"}`))();
    on("move", (p, l) => put(`${p.x} ${l.length}`))({ x: 3 }, [1, 2]);
    put(`${pair((a, b) => a * b)(3, 4)}`);
    lead((a, b) => put(`${a} ${b}`))("lead", 5);
    let sum = 0;
    const f = on("add", (n, q) => { sum += q; });
    for (let i = 0; i < 10; i++) f("k" + i, i);
    put(`${sum}`);
    assert(got == "x 3;none;3 2;12;lead 5;45;", got);
    print("done.");
}

main();
