// What a file that exports gives other files: its own compile and theirs choose the same type for `hidden`, `total`, `Box.w`,
// from what the file writes (#2911)
let hidden = 0;
export let total = 0;
export let count = 0;
export function add(v: number) { hidden += v; total += v; count++; }
export function getHidden() { return hidden; }
export class Box {
    w = 1;
    h = 2;
    n = 0;
    tag = 7;
    cells = [0, 0];
    setW(v: number) { this.w = v; this.cells[1] = v; }
    area() { return this.w * this.h; }
}
export function sum(xs: { v: number }[]) { let s = 0; for (const x of xs) s += x.v; return s; }
export function viaCall(f: (g: (x: number) => void) => void) { let s = 0; f(x => { s += x; }); return s; }
export const table = [0, 0];
export const place = { x: 0, y: 1 };
export function put(i: number, v: number) { table[i] = v; place.x = v; }
export function scale(x: number, k = 2) { return x * k; }
export function halfOf(x: number) { return scale(x, 0.5); }
