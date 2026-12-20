// A Symbol.toPrimitive giving a union (`string | number`) is cast by the member it holds: `+o` of one giving "5" is 5.
// It was read as the hint's type whatever it held, a string's pointer read as a number (1.09e-311, #2004)
const s = {
    [Symbol.toPrimitive](hint: string): string | number {
        return hint === "number" ? "5" : "text";
    }
};

const n = {
    [Symbol.toPrimitive](hint: string): string | number {
        return hint === "number" ? 7 : "seven";
    }
};

const b = {
    [Symbol.toPrimitive](hint: string): number | boolean {
        return hint === "number" ? 2.5 : true;
    }
};

function main() {
    assert(+s == 5, "a string given for the number hint");
    assert(+s + 1 == 6, "and added to");
    assert(-s == -5, "negated");
    assert(`${s}` == "text", "the string hint");

    assert(+n == 7, "a number given for the number hint");
    assert(n * 2 == 14, "multiplied");
    assert(`${n}` == "seven", "its string");

    assert(+b == 2.5, "a number of a number | boolean");

    print("done.");
}
