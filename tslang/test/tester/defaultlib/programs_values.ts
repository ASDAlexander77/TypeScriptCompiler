// names of the library in a program, values of generators, values held as any (#3007, #3015, #3018)
function* g_t7a1(n: number): Generator<number, string, unknown> { for (let i = 0; i < n; i++) yield i; return "end"; }
let s_t7a1 = 0; for (const x of g_t7a1(4)) s_t7a1 += x; console.log(s_t7a1, [...g_t7a1(3)].join());
function* h_t7a1(): Generator<number, boolean> { yield* g_t7a1(2); if (s_t7a1 > 100) return false; yield 9; return true; } console.log(Array.from(h_t7a1()).join());
console.log("--");
function* ids_t7a5(): Generator<number, string, undefined> { let i = 0; while (true) yield i++; } const it_t7a5 = ids_t7a5(); it_t7a5.next(); console.log(it_t7a5.next().value);
console.log("--");
console.log("done.");
