// `+v`, `-v` and `~v` of a number read out of a union that may hold a string: a new number, which takes nothing of
// the union. Under -mm=own `+o` of an object whose Symbol.toPrimitive gives `string | number` was "a value takes a
// second reference" (#2001)
const object1 = {
    [Symbol.toPrimitive](hint: string): string | number {
        if (hint === "number") {
            return 10;
        }
        return "text";
    }
};

function pick(k: number): string | number {
    if (k > 0) return k * 2;
    return "none";
}

function main() {
    assert(+object1 == 10, "+ of a toPrimitive object");
    assert(`${object1}` == "text", "its string");

    const v = pick(3);
    if (typeof v == "number") {
        assert(-v == -6, "- of a union's number");
        assert(~v == -7, "~ of a union's number");
        assert(+v == 6, "+ of a union's number");
    }

    let sum: number = 0;
    for (let i = 1; i <= 3; i++) {
        const w = pick(i);
        if (typeof w == "number") sum += -w;
    }
    assert(sum == -12, "in a loop");

    print("done.");
}
