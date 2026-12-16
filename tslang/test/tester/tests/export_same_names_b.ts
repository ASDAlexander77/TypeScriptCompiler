let hidden = "b";
export function name(): string { hidden += "!"; return hidden; }
export class Kind { s = "x"; hello(): string { return "kind b" + this.s; } }
export class Box<T> { constructor(public value: T) { } count(): number { return 2; } }
export const size = 20;
