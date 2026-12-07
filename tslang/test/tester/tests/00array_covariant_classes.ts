// An array of a derived class given where an array of its base is expected (TSLANG 261): arrays are covariant, as in
// TypeScript, and the array is the one given - with `| null` elements and without, a virtual method through it.
class Base {
    id = 1;
    name(): string {
        return "base";
    }
}

class Derived extends Base {
    x = 2;
    name(): string {
        return "derived";
    }
}

function sum(items: (Base | null)[]): number {
    let n = 0;
    for (const i of items) {
        if (i) {
            n += i.id;
        }
    }
    return n;
}

function names(items: Base[]): string {
    let s = "";
    for (const i of items) {
        s += i.name();
    }
    return s;
}

function count(items: Base[]): number {
    return items.length;
}

function main() {
    const list: (Derived | null)[] = [new Derived(), null, new Derived()];
    assert(sum(list) == 2, "sum");

    const plain: Derived[] = [new Derived(), new Derived()];
    assert(names(plain) == "derivedderived", "names");
    assert(count(plain) == 2, "count");

    print("done.");
}
