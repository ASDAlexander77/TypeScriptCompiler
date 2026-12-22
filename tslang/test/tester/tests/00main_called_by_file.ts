// What a `function main` that the file calls itself makes is named the same in both of the compiler's passes (#2399): a
// generic class in it was made under two names, and an `any` holding an object of it read no member.
interface Shape { area(): number }

function main() {
    class Box<A> {
        constructor(public f: A) {}
        get(): A { return this.f; }
    }

    class Sq implements Shape {
        constructor(public w: number) {}
        area() { return this.w * this.w; }
    }

    const n: any = new Box<number>(5);
    assert((n.f as number) == 5);
    assert((n["f"] as number) == 5);
    assert("f" in n);

    const s: any = new Box<string>("t");
    assert((s.f as string) == "t");
    n.f = 7;
    assert((n.f as number) == 7);

    const q: any = new Sq(3);
    assert((q.w as number) == 3);
    const shape: Shape = q as Sq;
    assert(shape.area() == 9);

    const b = new Box<number[]>([1, 2]);
    assert(b.get().length == 2);
}

main();
print("done.");
