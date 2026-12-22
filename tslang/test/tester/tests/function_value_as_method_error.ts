// A function value can't be stored where a method is, which is called with its object: it read its arguments one off (#2209).
// (a member the file assigns to is a function field, #2221, but not where a method of that name says `this`.)
type G = { n: number, next(v: number): void };
const next = (v: number) => print(v);
const g: G = { n: 1, next(v) { this.n = v; } };
g.next = next;
