// The text of a number, as JavaScript writes it: the shortest digits that read back as the number. Integers and
// short fractions are written without the C library (sprintf and strtod, tried for one precision after another,
// were most of the time of a program that writes numbers); the table is Node's own output.

let count: number = 0;

function check(value: number, text: string) {
    const written = "" + value;
    if (written != text) {
        print("got", written, "expected", text);
        assert(false, "number text");
    }

    // a template and an array's element are written by the same routine
    assert(`${value}` == text, "template");
    count++;
}

function table() {
    check(0.0, "0");
    check(-0.0, "0");
    check(1.0, "1");
    check(-1.0, "-1");
    check(9.0, "9");
    check(10.0, "10");
    check(99.0, "99");
    check(100.0, "100");
    check(123456789.0, "123456789");
    check(2147483647.0, "2147483647");
    check(2147483648.0, "2147483648");
    check(-2147483648.0, "-2147483648");
    check(4294967295.0, "4294967295");
    check(4294967296.0, "4294967296");
    check(9007199254740991.0, "9007199254740991");
    check(9007199254740992.0, "9007199254740992");
    check(9007199254740994.0, "9007199254740994");
    check(-9007199254740991.0, "-9007199254740991");
    check(123456789012345680000.0, "123456789012345680000");
    check(999999999999999900000.0, "999999999999999900000");
    check(1e21, "1e+21");
    check(1.5e21, "1.5e+21");
    check(1e22, "1e+22");
    check(1e100, "1e+100");
    check(1.7976931348623157e308, "1.7976931348623157e+308");
    check(0.1, "0.1");
    check(0.2, "0.2");
    check(0.3, "0.3");
    check(-0.5, "-0.5");
    check(0.25, "0.25");
    check(0.1+0.2, "0.30000000000000004");
    check(1.0/3.0, "0.3333333333333333");
    check(2.0/3.0, "0.6666666666666666");
    check(-2/3.0, "-0.6666666666666666");
    check(10.0/3.0, "3.3333333333333335");
    check(100.0/7.0, "14.285714285714286");
    check(1e6/7.0, "142857.14285714287");
    check(1e14/7.0, "14285714285714.285");
    check(1e15/7.0, "142857142857142.84");
    check(1e16/7.0, "1428571428571428.5");
    check(4.35, "4.35");
    check(1.005, "1.005");
    check(2.675, "2.675");
    check(8.345, "8.345");
    check(1.1*1.1, "1.2100000000000002");
    check(0.07*100.0, "7.000000000000001");
    check(1234.5678, "1234.5678");
    check(99999.99999, "99999.99999");
    check(999999999999999.9, "999999999999999.9");
    check(999999999999999.5, "999999999999999.5");
    check(99999999999999.98, "99999999999999.98");
    check(100000000000000.02, "100000000000000.02");
    check(123456789.123456789, "123456789.12345679");
    check(0.01, "0.01");
    check(0.001, "0.001");
    check(0.0001, "0.0001");
    check(0.00001, "0.00001");
    check(0.000001, "0.000001");
    check(0.0000015, "0.0000015");
    check(0.0000012345678901234567, "0.0000012345678901234567");
    check(0.0000001, "1e-7");
    check(1.5e-7, "1.5e-7");
    check(1.23e-10, "1.23e-10");
    check(5e-324, "5e-324");
    check(2.2250738585072014e-308, "2.2250738585072014e-308");
    check(4.4501477170144023e-308, "4.4501477170144023e-308");
    check(1e-100, "1e-100");
    check(1.0/1024.0, "0.0009765625");
    check(1.0/1048576.0, "9.5367431640625e-7");
    check(3.0/8.0, "0.375");
    check(1000000.5, "1000000.5");
    check(4503599627370496.5, "4503599627370496");
    check(4503599627370495.5, "4503599627370495.5");
    check(2251799813685248.25, "2251799813685248");
    check(72057594037927936.0, "72057594037927940");
    check(18014398509481984.5, "18014398509481984");
    check(0.1*3.0, "0.30000000000000004");
    check(1.0-0.9, "0.09999999999999998");
    check(1e23, "1e+23");
    check(9.5e-7, "9.5e-7");
    check(0.00000099999999999999991, "0.000001");
    check(1e-5/3.0, "0.0000033333333333333337");
    check(0.30000000000000004, "0.30000000000000004");
    check(5.5e14/8.0, "68750000000000");
    check(1e15, "1000000000000000");
    check(1e15+0.125, "1000000000000000.1");
    check(999999999999999.0, "999999999999999");
    check(1000000000000001.0, "1000000000000001");
    check(1.0 / 0.0, "Infinity");
    check(-1.0 / 0.0, "-Infinity");
    check(0.0 / 0.0, "NaN");
}

// a hash of the texts of 12000 numbers, the same one Node gets of them
let hash: number = 0;

function add(text: string) {
    for (let i = 0; i < text.length; i++) {
        const code: int = text[i];
        hash = (hash * 31 + code) % 1000003;
    }
}

let seed: number = 12345;

function random(): number {
    seed = (seed * 48271) % 2147483647;
    return seed / 2147483647;
}

function many() {
    for (let i: number = 0; i < 2000; i++) {
        add("" + i / 100);
        add("" + i / 3);
        add("" + random());
        add("" + (-random() * 1e10));
        const whole: i64 = random() * 1e6;
        const thousands: number = whole;
        add("" + thousands / 1000);
        add("" + i * 1e-7);
    }

    assert(hash == 784136, "hash of many");
}

function integers() {
    const a: i32 = -2147483648;
    const b: i64 = -9223372036854775807;
    const c: u64 = 18446744073709551615;
    const d: u8 = 255;
    const e: i8 = -128;
    const f: u16 = 65535;
    const g: i16 = -32768;
    const h: u32 = 4294967295;
    const z: i32 = 0;
    assert("" + a == "-2147483648", "i32");
    assert("" + b == "-9223372036854775807", "i64");
    assert("" + c == "18446744073709551615", "u64");
    assert("" + d == "255", "u8");
    assert("" + e == "-128", "i8");
    assert("" + f == "65535", "u16");
    assert("" + g == "-32768", "i16");
    assert("" + h == "4294967295", "u32");
    assert(`${z}|${a}` == "0|-2147483648", "template of integers");
}

table();
many();
integers();
assert(count == 91, "all checked");
print("done.");
