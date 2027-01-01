// names of the library in a program, values of generators, values held as any (#3007, #3015, #3018)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type Worker_t6a1 = { name: string }; const w_t6a1: Worker_t6a1 = { name: "A" }; note(w_t6a1.name);
check("t6a1", "A|");

type Headers_t6a2 = { a: string }; const w_t6a2: Headers_t6a2 = { a: "A" }; note(w_t6a2.a);
check("t6a2", "A|");

interface Headers_t6a3 { a: string } const w_t6a3: Headers_t6a3 = { a: "A" }; note(w_t6a3.a);
check("t6a3", "A|");

export interface Headers_t6a4 { a: string } export interface Worker_t6a4 { n: number } const w_t6a4: Headers_t6a4 = { a: "A" }; const k_t6a4: Worker_t6a4 = { n: 2 }; note(w_t6a4.a, k_t6a4.n);
check("t6a4", "A 2|");

interface Task_t6a6<T> { v: T } interface Worker_t6a6<T> { v: T; go(): T } class W2_t6a6 implements Worker_t6a6<number> { v = 1; go() { return this.v; } } const w_t6a6: Worker_t6a6<number> = new W2_t6a6(); const q_t6a6: Task_t6a6<string> = { v: "s" }; note(w_t6a6.go(), q_t6a6.v);
check("t6a6", "1 s|");

enum Event_t6a8 { A, B } const e_t6a8: Event_t6a8 = Event_t6a8.B; note(e_t6a8 === Event_t6a8.B);
check("t6a8", "true|");

print("done.");
