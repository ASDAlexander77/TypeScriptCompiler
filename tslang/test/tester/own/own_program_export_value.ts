// -mm=own: a program's exported function used as a value is open for that reason, not only its export: a
// call through the value is told nothing, so keeping its parameter stays the error (it segfaulted when closed).
export class Tag { constructor(public name: string) {} }
export class Holder { tag: Tag = new Tag("z"); }
export function store(h: Holder, t: Tag) { h.tag = t; }
function churn(): number { let s = 0; for (let k = 0; k < 64; k++) { const t = [777, 778]; s += t.length; } return s; }
function main() {
    let n = 0;
    for (let r = 0; r < 3000; r++) { const h = new Holder(); const fns = [store]; fns[0](h, new Tag("b" + r)); churn(); n += h.tag.name.length; }
    print(n);
}
