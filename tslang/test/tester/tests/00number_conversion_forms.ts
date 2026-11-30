// A string read as a number as JavaScript reads it. Number(s) and +s read the whole string, white space around
// it skipped: "" is 0 and anything left over NaN (strtod gave 0 for "abc" and 12 for "12px"). parseFloat reads
// the number at the start: NaN where there is none (it gave 0), and no hexadecimal.
// `+` and `==` ask an object's [Symbol.toPrimitive] with the hint "default" (it was given "string").
function toNumber(s: string): number {
    return +s;
}

function main() {
    assert(isNaN(toNumber("abc")), "Number('abc') is NaN");
    assert(toNumber("") == 0, "Number('') is 0");
    assert(toNumber("   ") == 0, "white space alone is 0");
    assert(toNumber(" 12 ") == 12, "white space around it is skipped");
    assert(isNaN(toNumber("12px")), "anything after it is NaN");
    assert(toNumber("0x10") == 16, "hexadecimal");
    assert(toNumber("-1.5e3") == -1500, "an exponent");
    assert(toNumber("Infinity") == Infinity, "Infinity");

    const texts = ["abc", "12px", "  -2.5abc", "0x10", ".5"];
    assert(isNaN(parseFloat(texts[0])), "parseFloat('abc') is NaN");
    assert(parseFloat(texts[1]) == 12, "parseFloat reads the number at the start");
    assert(parseFloat(texts[2]) == -2.5, "after white space");
    assert(parseFloat(texts[4]) == 0.5, "a fraction");

    const hinted = { [Symbol.toPrimitive](hint: string) { return hint; } };
    assert(hinted + "" == "default", "+ asks with 'default'");
    assert(`${hinted}` == "string", "a template asks with 'string'");

    print("done.");
}
