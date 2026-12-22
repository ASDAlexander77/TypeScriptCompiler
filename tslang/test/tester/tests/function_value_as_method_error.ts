// A function value can't be stored where a method is, which is called with its object: it read its arguments one off (#2209).
type G = { next(v: number): void };
const next = (v: number) => print(v);
const g: G = { next(v) { } };
g.next = next;
