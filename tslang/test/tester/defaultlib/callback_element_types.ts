// The elements a callback makes are of the type asked for (#2742)
let got = "";
function put(text: string) { got += text + ";"; }

interface Edge { to: number; w: number }
class Node1 { near: Node1[] = []; constructor(public id: number) { } }
type Rows = { rows: number[][] };

function graph(n: number): Edge[][] { return [1, 2, 3].map(() => []); }
function edges(g: Edge[][]) { let s = 0; for (const es of g) for (const e of es) s += e.w; return s; }

function main() {
    const g: Edge[][] = [1, 2, 3].map(() => []);
    g[1].push({ to: 1, w: 2 });
    put(`${g.length} ${g[1].length} ${g[0].length} ${g[1][0].w}`);
    const h = graph(3);
    h[2].push({ to: 0, w: 5 });
    put(`${edges(h)} ${edges([1].map(() => []))}`);
    const m = [1, 2].map<number[]>(() => []);
    m[0].push(4);
    put(`${m[0][0]} ${m[1].length}`);
    const r: Rows = { rows: [1, 2].map((x) => x > 1 ? [x] : []) };
    put(`${r.rows[0].length} ${r.rows[1][0]}`);
    let later: string[][];
    later = ["a"].map(() => []);
    later[0].push("z");
    put(`${later[0][0]}`);
    const nodes: Node1[] = [1, 2].map(i => new Node1(i));
    nodes[0].near.push(nodes[1]);
    put(`${nodes[0].near[0].id}`);
    assert(got == "3 1 0 2;5 0;4 0;0 2;z;2;", got);
    print("done.");
}

main();
