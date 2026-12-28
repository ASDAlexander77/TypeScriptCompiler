// The program's own NaN and Infinity are not the ones the code the compiler writes means: undefined as a number was the
// program's NaN (#2620)

const NaN = 1;
const Infinity = 2;

function asNumber(a: any): number {
    return <number>a;
}

function ofParameter(NaN: number): number {
    const u: any = undefined;
    const n = <number>u;
    return n != n ? NaN : -1;
}

function main() {
    const n = asNumber(undefined);
    assert(n != n, "undefined is NaN");
    assert(asNumber(null) == 0, "null is 0");
    assert(asNumber("7") == 7, "a string");
    assert(ofParameter(4) == 4, "a parameter named NaN");
    assert(NaN == 1 && Infinity == 2, "the program's own");
    print("done.");
}
