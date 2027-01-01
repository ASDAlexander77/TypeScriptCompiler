// A class whose fields hold less than an interface's is that interface without `implements` (#3047): read as what the interface
// has, and what is written is checked. Node stores any value; a field of the class can't, and says so by a TypeError.
interface Counted { n: number; }
class Counter { n = 1; inc() { this.n++; } }

interface Named { v: string | number; w: string | null; o?: number; }
class Name { v = "s"; w = "t"; o = 5; }

class Base { k = 1; }
class Derived extends Base { z = 2; }
interface HasBase { b: Base | null; readonly r: number; }
class Holder { b = new Derived(); readonly r = 4; }

interface INode { v: number; next: INode | null; }
class TreeNode { v = 1; next: TreeNode | null = null; }
interface IOther { v: number; next?: IOther; }
class Other { v = 1; next?: Other; }

interface Animal { name: string; }
class Dog { name = "rex"; }
interface Owner { pet: Animal; age: number; }
class Man { pet = new Dog(); age = 40; }

function throws(f: () => void) {
    try { f(); } catch (e) { return true; }
    return false;
}

function sum(n: INode | null): number { return n ? n.v + sum(n.next) : 0; }

function main() {
    const counter = new Counter();
    const counted: Counted = counter;
    counter.inc();
    counted.n += 1;
    assert(counted.n == 3 && counter.n == 3 && counted.n / 2 == 1.5, "a whole number");

    const name = new Name();
    const named: Named = name;
    assert(named.v === "s" && named.w === "t" && named.o === 5, "one of a union");
    named.v = "u" + 1;
    named.w = "x" + 2;
    assert(name.v == "u1" && name.w == "x2", "written");
    assert(throws(() => { named.v = 7; }) && throws(() => { named.w = null; }) && throws(() => { named.o = undefined; }), "checked");
    assert(name.v == "u1" && name.w == "x2" && name.o == 5, "not written");

    const holder: HasBase = new Holder();
    assert(holder.b!.k == 1 && holder.r == 4, "a subclass, readonly");
    holder.b = new Derived();
    assert(throws(() => { holder.b = new Base(); }), "a base for a subclass");

    const node = new TreeNode();
    const inode: INode = node;
    assert(inode.next === null, "null");
    inode.next = new TreeNode();
    inode.next!.v = 5;
    assert(node.next!.v == 5 && sum(inode) == 6, "its own class");
    assert(throws(() => { inode.next = { v: 1, next: null }; }), "another object");
    inode.next = null;
    assert(node.next === null, "null written");

    const other = new Other();
    const iother: IOther = other;
    assert(iother.next === undefined, "missing");
    iother.next = new Other();
    iother.next!.v = 9;
    assert(other.next!.v == 9, "set");
    iother.next = undefined;
    assert(other.next === undefined, "missing again");

    const owners: Owner[] = [new Man(), { pet: { name: "q" }, age: 1.5 }];
    let all = "";
    for (const owner of owners) all += owner.pet.name + owner.age + " ";
    assert(all == "rex40 q1.5 ", all);
}

main();
print("done.");
