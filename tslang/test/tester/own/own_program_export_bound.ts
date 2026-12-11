// -mm=own: a method of a program's exported class taken as a bound value and called through it.
export class Tag { constructor(public name: string) {} }
export class Holder { tag: Tag = new Tag("z"); put(t: Tag) { this.tag = t; } }
function main() { let n = 0; for (let r = 0; r < 3000; r++) { const h = new Holder(); const f = h.put; f(new Tag("b" + r)); n += h.tag.name.length; } print(n); }
