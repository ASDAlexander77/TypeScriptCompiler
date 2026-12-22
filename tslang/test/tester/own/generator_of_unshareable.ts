// A generator over elements that can't have a second owner is made a stub under -mm=own. Its hidden `__close` returns void,
// and the stub returned a value: "'llvm.return' op expected no operands", without --opt.
class Item { constructor(public n: string) {} }

class Box<T> {
    data: T[] = [];

    add(v: T) { this.data.push(v); }

    @sharesElements
    *all() { for (const v of this.data) yield v; }

    @sharesElements
    each() { return this.all(); }
}

const b = new Box<Item>();
b.add(new Item("a"));
assert(b.data.length == 1);
assert(b.data[0].n == "a");
print("done.");
