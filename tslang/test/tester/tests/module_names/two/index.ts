export function name(): string { return "two"; }
export const list: string[] = ["x"];
let count = 50;
export function next(): number { return ++count; }
export class Kind { v = 2; hello(): string { return "kind two"; } }
export interface Shape { z: string }
export class Box<T> { constructor(public value: T) { } get(): T { return this.value; } size(): number { return 2; } }
export function same<T>(x: T): string { return "two"; }
export default function main_two(): string { return "default two"; }
