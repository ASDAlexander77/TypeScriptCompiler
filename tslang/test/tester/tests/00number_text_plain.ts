// A text read as a number (`+text`, `<number>text`): a sign, up to 15 digits and a point among them are read by the
// compiler's own routine (#2480), every other text by strtod as before. Both give the same number.
function same(a: number, b: number) { return a == b || (a != a && b != b); }

function main() {
    const texts = ["42", "-3.25", "0.001", "+7", ".5", "5.", "-0", "000123", "123456789012345", "1234567890123456", "0.1",
        "0.30000000000000004", "1e5", "1E-3", "0x10", "0b101", "0o17", " 12 ", "\t3.5\n", "", "  ", "12px", "1.5.3", "abc", ".",
        "-", "+", "Infinity", "-Infinity", "1_000", "99999999999999.9", "0.000000000000001", "123.456789012345",
        "9007199254740993", "4.35", "2.675", "1.005", "-.25", "+.5e1", "00.5", "1.", "-1.e2", "1e", "1x", "- 1", "+-1", "1 2",
        "0.000000000000000", "999999999999999", "0000000000000001", "1.7976931348623157e308", "5e-324", "-12.50 "];
    const wants = [42, -3.25, 0.001, 7, 0.5, 5, -0, 123, 123456789012345, 1234567890123456, 0.1,
        0.30000000000000004, 1e5, 1e-3, 16, 5, 15, 12, 3.5, 0, 0, NaN, NaN, NaN, NaN,
        NaN, NaN, Infinity, -Infinity, NaN, 99999999999999.9, 0.000000000000001, 123.456789012345,
        9007199254740993, 4.35, 2.675, 1.005, -0.25, 5, 0.5, 1, -100, NaN, NaN, NaN, NaN, NaN,
        0, 999999999999999, 1, 1.7976931348623157e308, 5e-324, -12.5];
    assert(texts.length == wants.length);
    for (let i = 0; i < texts.length; i++) {
        const n = +texts[i];
        if (!same(n, wants[i])) print("read", texts[i], "as", n, "not", wants[i]);
        assert(same(n, wants[i]));
        assert(same(<number>texts[i], wants[i]));
    }

    // the sign of a zero
    assert(1 / +"-0" == -Infinity && 1 / +"0" == Infinity && 1 / +"-0.00" == -Infinity);

    // every text of two decimals reads as the number that is written back as it
    let bad = 0;
    for (let i = 0; i < 100000; i++) {
        const whole = (i * 7919) % 100000, cents = i % 100;
        const text = whole + "." + (cents < 10 ? "0" : "") + cents;
        const written = cents == 0 ? "" + whole : cents % 10 == 0 ? whole + "." + (cents / 10) : text;
        if ("" + (+text) != written) bad++;
    }

    assert(bad == 0);
    print("done.");
}
main();
