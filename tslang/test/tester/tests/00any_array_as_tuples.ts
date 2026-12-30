// An array held as `any`, read as one of tuples, arrays or unions (#2754)
let got = "";
function put(text: string) { got += text + ";"; }

function tuples() {
    { const a: any = [1, "a"]; const b = a as [number, string]; put(`${b[0]} ${b[1]}`); }
    { const a: any = [1.5, "a"]; const b = a as [number, string]; put(`${b[0]} ${b[1]}`); }
    { const a: any = ["a", 1]; const b = a as [string, number]; put(`${b[0]} ${b[1]}`); }
    { const a: any = [1, 2]; const b = a as [number, number]; put(`${b[0]} ${b[1]}`); }
    { const a: any = [["k", 1], ["l", 2]]; const b = a as [string, number][]; put(`${b.length} ${b[1][1]}`); }
    { const n: number = 4; const a: any = ["k", n]; const b = a as [string, number]; put(`${b[1]}`); }
    { const a: any = ["k", true, 3]; const b: [string, boolean, number] = a; put(`${b[2]}`); }
    { const f = (p: [string, number]) => p[1]; const g: (p: any) => number = f; put(`${g(["k", 5])}`); }
    { const a: any = { x: 1, s: "q" }; const b = a as { x: number; s: string }; put(`${b.x} ${b.s}`); }
    { const xs: any[] = [1, "a"]; const a: any = xs; const b = a as [number, string]; put(`${b[0]} ${b[1]}`); }
}

function arrays() {
    { const a: any = [{ x: 1 }, { x: 2 }]; const b = a as { x: number }[]; put(`${b[1].x} ${b.length}`); }
    { const a: any = [[1, 2], [3]]; const b = a as number[][]; put(`${b[0][1]} ${b[1].length}`); }
    { const a: any = ["q", null]; const b = a as (string | null)[]; put(`${b[0]} ${b[1]}`); }
    { const a: any = [1, "s", true]; const b = a as (number | string | boolean)[]; put(`${b[0]} ${b[1]} ${b[2]}`); }
    { const a: any = [{ x: 1, s: "a" }, { x: 2.5, s: "b" }]; const b = a as { x: number; s: string }[]; put(`${b[0].x} ${b[1].x} ${b[1].s}`); }
    { const a: any = { p: [1, 2], q: [["k", 1]] }; const b = a as { p: number[]; q: [string, number][] }; put(`${b.p[1]} ${b.q[0][1]}`); }
    { const a: any = [["k", { v: 3 }]]; const b = a as [string, { v: number }][]; put(`${b[0][1].v}`); }
    { const a: any = [["k", 1, 2], ["l", 3, 4]]; const b = a as [string, number, number][]; let s: number = 0; for (const [k, x, y] of b) s += x * y; put(`${s}`); }
    { const a: any = []; const b = a as [string, number][]; put(`${b.length}`); }
    { const a: any = [[1, 2], [3, 4]]; const b = a as [number, number][]; put(`${b[1][0] + b[0][1]}`); }
    { const a: any = ["x"]; const b = a as [string, number?]; put(`${b[0]} ${b[1]}`); }
    { const src: [string, number][] = [["z", 9]]; const a: any = src; const b = a as [string, number][]; b.push(["y", 1]); put(`${src.length} ${b[0][1]}`); }
    { const a: any = [1.5, 2]; const b = a as [number, number]; const [p, q] = b; put(`${p + q}`); }
}

function main() {
    tuples();
    arrays();
    assert(got == "1 a;1.5 a;a 1;1 2;2 2;4;3;5;1 q;1 a;2 2;2 1;q null;1 s true;1 2.5 b;2 1;3;14;0;5;x undefined;2 9;3.5;", got);
    print("done.");
}

main();
