// A function made a value of type any has an adapter (`.any_call_1_1<...>`), whose type is that of
// `Shape.next(other)`: the optimizer must not test `s.next` against it (speculative-any-adapter.cmake).
class Shape {
    size = 1;
    next(other: Shape): Shape {
        return other;
    }
}

class Square extends Shape {
    next(other: Shape): Shape {
        return this;
    }
}

function pick(n: number): Shape {
    return n > 1 ? new Square() : new Shape();
}

function same(x: Shape) {
    return x;
}

export function step(s: Shape): Shape {
    return s.next(s);
}

function main() {
    const f: any = same;
    const g = <(x: Shape) => Shape>f;
    assert(g(pick(0)).size == 1);
    assert(step(pick(2)).size == 1);
    print("done");
}
