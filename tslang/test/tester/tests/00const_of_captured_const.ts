// A `const` in an arrow or a nested function given a value the function captures (`const j = k`, `k` a const
// of the function around it): finding what the function captures, the const was folded to the outer value
// itself and taken for an outer variable of its own name, which the function around had none of ("can't resolve
// name: j"). Numbers, strings, and objects of the outer const, read and passed on.

class Box {
    constructor(public v: number) {}
}

function main() {
    const n = 64;
    const k = n * 2;
    const s = "a" + n;
    const box = new Box(n + 1);

    const f = () => {
        const j = k;
        const t = s;
        const b = box;
        return j + t.length + b.v;
    };
    assert(f() == 128 + 3 + 65, "an arrow's consts of the values it captures");

    function g(): string {
        const t = s;
        const j = k;
        return t + ":" + j;
    }
    assert(g() == "a64:128", "a nested function's consts of the values it captures");

    const h = () => {
        const inner = () => {
            const j = k;
            return j + 1;
        };
        return inner();
    };
    assert(h() == 129, "an arrow in an arrow, its const of a value both capture");

    print("done.");
}
