export function name(): string { return "one"; }
export const list: number[] = [1, 2];
let count = 5;
export function next(): number { return ++count; }
export class Kind { v = 1; hello(): string { return "kind one"; } }
export interface Shape { q: number }
export class Box<T> { constructor(public value: T) { } get(): T { return this.value; } }
export function same<T>(x: T): T { return x; }
export default function main_one(): string { return "default one"; }
