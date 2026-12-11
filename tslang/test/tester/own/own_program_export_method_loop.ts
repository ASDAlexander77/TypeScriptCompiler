// -mm=own: a method of a program's exported class that keeps its parameter (closed: USER RULING 2026-12-10) is
// called through the class's vtable; that call is told the method keeps its argument, and does not release it after
// (it did: a double free on the second round).
export class Tag { constructor(public name: string) {} }
export class Holder { tag: Tag = new Tag("z"); put(t: Tag) { this.tag = t; } }

function main() {
    let n = 0;
    for (let r = 0; r < 30000; r++) {
        const h = new Holder();
        h.put(new Tag("b" + r));
        n += h.tag.name.length;
    }
    print(n);
}
