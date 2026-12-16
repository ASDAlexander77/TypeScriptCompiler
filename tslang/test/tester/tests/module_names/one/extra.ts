// @value and one-signature interfaces named through a module, and a private name the other modules have too
let hidden = 10;
function helper(): number { return hidden++; }
export function count(): number { return helper(); }
@value
export class Pt { constructor(public readonly x: number) { } static add(a: Pt, b: Pt) { return new Pt(a.x + b.x); } }
export function origin(): Pt { return new Pt(1); }
export interface Twice { (x: number): number }
export function apply(f: Twice, x: number): number { return f(x); }
export type Pair<T> = { a: T, b: T };
export enum Color { Red = 3, Blue = 4 }
export namespace Deep { export const depth = 7; export class In { v = 8; } }
