// -mm=own: a program's exported functions and methods are closed (USER RULING 2026-12-10): 'store' and
// 'Holder.put' keep a parameter and 'first' lends one, with no @keeps or @lends, built by --emit=exe.
export class Tag { constructor(public name: string) {} }
export class Holder { tag: Tag = new Tag("z"); put(t: Tag) { this.tag = t; } }
export function store(h: Holder, t: Tag) { h.tag = t; }
export function first(h: Holder): Tag { return h.tag; }
function main() {
    const h = new Holder();
    store(h, new Tag("a"));
    h.put(new Tag("b"));
    const f = first(h);
    print(f.name);
    print("done.");
}
