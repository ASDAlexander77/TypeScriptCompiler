// the statements of an imported file run among its variables, in the order of the file (#2952)
const xs = [1, 2]; xs.push(3); export const len = xs.length;
const o = { v: 1 }; o.v = 7; export const w = o.v; export function getV() { return o.v; }
class C { n = 2; } const c = new C(); c.n = 5; export function getN() { return c.n; }
let t = 0; for (let i = 0; i < 4; i++) t += i; export const total = t;
const names: string[] = []; function reg(s: string) { names.push(s); return names.length; }
export const r1 = reg("a"); reg("b"); export const r2 = reg("c"); export const joined = names.length;
let big = false; if (w > 5) { big = true; } export const isBig = big;
