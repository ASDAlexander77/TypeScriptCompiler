// #2402: a function that only throws, a method written to be overridden, and one that throws in both arms
function fail(m: string): string {
    throw m;
}

function either(x: number): string {
    if (x > 0) {
        throw "up";
    } else {
        throw "down";
    }
}

class Shape {
    name(): string { throw "not implemented"; }
}

class Square extends Shape {
    constructor(private n: number) { super(); }
    name(): string { return "square" + this.n; }
}

function use(f: () => string): number {
    return f().length;
}

function useVirtual(s: Shape): number {
    return s.name().length;
}

function caught(f: () => string): string {
    try {
        return f();
    } catch (e: string) {
        return "caught " + e;
    }
}

function main() {
    for (let i = 0; i < 10; i++) assert(use(() => "ab" + i) == 3);
    const shapes: Shape[] = [new Square(1), new Square(22), new Shape()];
    assert(useVirtual(shapes[0]) == 7);
    assert(useVirtual(shapes[1]) == 8);
    assert(caught(() => shapes[2].name()) == "caught not implemented");
    assert(caught(() => fail("a")) == "caught a");
    assert(caught(() => either(1)) == "caught up");
    assert(caught(() => either(-1)) == "caught down");
    print("done.");
}
