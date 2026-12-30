// Functions given as ones of other rest arrays (#2745, #2751)
let got = "";
function put(text: string) { got += text + ";"; }

const len = (...a: number[]) => a.length; const g: (...a: any[]) => any = len; put(`${g(1, 2, 3)} ${g()}`);
const sum = (...a: number[]) => { let s: number = 0; for (const x of a) s += x; return s; }; const h: (...a: any[]) => any = sum; put(`${h(1, 2.5)} ${h()}`);
const j = (h: string, ...a: string[]) => h + a.join("-"); const k: (h: string, ...a: any[]) => string = j; put(`${k("a", "b", "c")} ${k("z")}`);
const w = (...a: any[]) => a.length; const v: (...a: string[]) => number = w; put(`${v("a", "b")}`);
function deb(f: (...a: any[]) => void) { return (...a: any[]) => f(...a); } deb((...n: number[]) => put(`${n.length} ${n[1]}`))(4, 5); let t = ""; deb((...n: string[]) => { t += n.join("+"); })("x", "y"); put(`${t}`);
const u: (...a: (number | string)[]) => number = (...a: any[]) => a.length; put(`${u(1, "a")}`);
const two: (a: number, ...r: any[]) => number = (...a: number[]) => a.length; put(`${two(1, 2, 3)}`);
const shp: (...a: any[]) => string = (...a: { n: string }[]) => a.map(x => x.n).join(); put(`${shp({ n: "p" }, { n: "q" })}`);
class C { m(...a: number[]) { return a.length; } } const c = new C(); const cm: (...a: any[]) => any = (...a) => c.m(...a); put(`${cm(1, 2)}`);

// indexOf<T>(this: T[], x: T) of a function of another type: T is the one that takes both (#2744)
type A = (p: any) => void;
const all: A[] = [];
function add(f: (p: number) => void) {
    all.push(f);
    put(`${all.indexOf(f)} ${all.lastIndexOf(f)} ${all.includes(f)}`);
}
add(p => put(`${p}`));
add(p => put(`${p + 1}`));

// ...and a memoizing wrapper of any function
const memo = <P extends unknown[], R>(f: (...a: P) => R) => { const c = new Map<string, R>(); return (...a: P): R => { const k = JSON.stringify(a); if (c.has(k)) return c.get(k)!; const r = f(...a); c.set(k, r); return r; }; };
let calls = 0;
const slow = memo((a: number, b: string) => { calls++; return b.repeat(a); });
put(`${slow(2, "x")} ${slow(2, "x")} ${slow(3, "y")} ${calls}`);
assert(got == "3 0;3.5 0;ab-c z;2;2 5;x+y;2;3;p,q;2;0 0 true;1 1 true;xx xx yyy 2;", got);
print("done.");
