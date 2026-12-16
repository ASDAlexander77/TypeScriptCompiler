// one of two modules of one library that export the same names (#1577), with a private one both have too (#1579)
import { name as other } from './export_same_names_b'
let hidden = 1;
export function name(): string { hidden++; return "a" + hidden; }
export function both(): string { return name() + other(); }
export class Kind { v = 1; hello(): string { return "kind a"; } }
export class Box<T> { constructor(public value: T) { } get(): T { return this.value; } }
export const size = 10;
