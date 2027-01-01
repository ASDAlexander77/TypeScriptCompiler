// ...those -mm=own refuses: generic methods of classes and interfaces, what a generator gives (#3004, #3005, #3013, #3021, #3022)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class Sh_t3i5 { scale<T>(f: (n: number) => T): T { return f(1); } } class Sq_t3i5 extends Sh_t3i5 { scale<T>(f: (n: number) => T): T { return f(2); } } class Cu_t3i5 extends Sq_t3i5 { scale<T>(f: (n: number) => T): T { return super.scale(f); } } class Ci_t3i5 extends Sh_t3i5 {}
const l_t3i5: Sh_t3i5[] = [new Sh_t3i5(), new Sq_t3i5(), new Cu_t3i5(), new Ci_t3i5()]; for (const s of l_t3i5) note(s.scale((n) => n * 10), s.scale((n) => "s" + n));
class Evens_t3i5<T> { pick<R>(f: (x: T) => R, ...more: number[]): R | undefined { return undefined; } } class En_t3i5 extends Evens_t3i5<number> { pick<R>(f: (x: number) => R, ...more: number[]): R | undefined { return f(more.length); } }
const ev_t3i5: Evens_t3i5<number> = new En_t3i5(); note(ev_t3i5.pick((x) => x + 1, 5, 6)); const es_t3i5 = new Evens_t3i5<string>(); note(es_t3i5.pick((x) => x.length));
check("t3i5", "10 s1|20 s2|20 s2|10 s1|3|undefined|");

print("done.");
