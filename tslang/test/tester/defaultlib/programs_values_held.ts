// ...those -mm=own refuses: names of the library in a program, values of generators, values held as any (#3007, #3015, #3018)
interface Worker_t6a7 { name: string; busy: boolean } interface Shop_t6a7 { workers: Worker_t6a7[]; best?: Worker_t6a7 } const s_t6a7: Shop_t6a7 = { workers: [{ name: "a", busy: false }] }; s_t6a7.best = s_t6a7.workers.find((w) => !w.busy); function idle_t6a7(ws: readonly Worker_t6a7[]): Worker_t6a7[] { return ws.filter((w) => !w.busy); } console.log(s_t6a7.best?.name, idle_t6a7(s_t6a7.workers).length); namespace N_t6a7 { export const x = 1; } class B_t6a7 implements Worker_t6a7 { name = "b"; busy = true; } const l_t6a7: Worker_t6a7 = new B_t6a7(); console.log(l_t6a7.name);
console.log("--");
type Ev_t7a6 = { k: string }; function* run_t7a6(log_t7a6: string[]): Generator<Ev_t7a6, { total: number }, undefined> { let t = 0; try { for (const k of ["a", "b"]) { t++; yield { k }; } return { total: t }; } finally { log_t7a6.push("f" + t); } }
const log_t7a6: string[] = []; for (const e of run_t7a6(log_t7a6)) log_t7a6.push(e.k); console.log(log_t7a6.join());
console.log("--");
const n_t7c3: any = [1, 2]; n_t7c3[2] = 3; n_t7c3["3"] = 4; console.log(n_t7c3.join(), n_t7c3.length); n_t7c3.length = 1; console.log(n_t7c3.length);
console.log("--");
const n_t7c4: any = { l: [] }; n_t7c4.l[0] = { a: 1 }; n_t7c4.l["1"] = { a: 2 }; console.log(JSON.stringify(n_t7c4)); for (const k in n_t7c4.l) console.log(k);
console.log("--");
const r_t7d1: any = {}; r_t7d1["a"] ??= []; r_t7d1["a"][0] = "x"; console.log(r_t7d1["a"].length);
console.log("--");
const r_t7d2: any = {}; r_t7d2["a"] = []; r_t7d2["a"][0] = "x"; console.log(r_t7d2["a"].length);
console.log("--");
const r_t7d3: any = {}; r_t7d3["a"] = r_t7d3["a"] ?? []; r_t7d3["a"][0] = "x"; console.log(r_t7d3["a"].length);
console.log("--");
const r_t7d4: any = {}; r_t7d4["m"] ??= {}; r_t7d4["m"]["k"] = 1; console.log(r_t7d4["m"]["k"]);
console.log("--");
const r_t7d5: any = {}; r_t7d5["m"] = {}; r_t7d5["m"]["k"] = 1; console.log(r_t7d5["m"]["k"]);
console.log("--");
const r_t7d6: any = {}; r_t7d6["m"] = r_t7d6["m"] || {}; r_t7d6["m"]["k"] = 1; console.log(r_t7d6["m"]["k"]);
console.log("--");
const r_t7d8: any = {}; if (!r_t7d8.m) r_t7d8.m = {}; r_t7d8.m["k"] = 1; r_t7d8.m.l = [1]; r_t7d8.m.l.push(2); console.log(JSON.stringify(r_t7d8)); function f_t7d8(o: any) { o.x = {}; o.x.y = 1; return o; } console.log(JSON.stringify(f_t7d8({})));
console.log("--");
console.log("done.");
