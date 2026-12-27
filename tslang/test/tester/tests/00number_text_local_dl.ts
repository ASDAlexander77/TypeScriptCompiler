// The text of a number inside a larger text (#2563): the number's own text is a block of the function's, on the
// stack, and its length comes from the routine that wrote it - `id=${r} x=${k}` made three blocks of the heap
// and read each number's text again to measure it.
export function digits(r: int): number {
    return r.toString().length;
}

export function fraction(x: number): number {
    return x.toString().length + `${x}`.length;
}

export function line(r: int, k: int): string {
    return `id=${r} x=${k} ok`;
}

export function sum(r: int, x: number): string {
    return "r=" + r + ", x=" + x;
}

// (what is kept is on the heap still)
let kept: string = "";
export function keep(r: int): number {
    kept = r.toString();
    return kept.length;
}

export function many(n: int): number {
    let c: number = 0;
    for (let r = 0; r < n; r++) {
        const s = `id=${r} x=${r & 15} ok`;
        c += s.length + r.toString().length + (r * 0.5).toString().length;
    }

    return c;
}

// each pass of a loop writes its own digits: the text of a pass is read by a call before the next pass writes
// (the calls were marked as reading nothing of the stack, and every text got the last pass's digits)
// a number appended to a text being built (`s += n`, what `join` does, #2571): the append asks whether the number's
// text is the builder's own buffer and whether it is null; a block just made is neither, and stays on the stack
export function listed(a: number[]): string {
    let s = "";
    for (let i = 0; i < a.length; i++) {
        if (i > 0) s += ",";
        s += a[i];
    }

    return s;
}

class Named { name = ""; }
function numbered(o: Named, n: int) { for (let i = 0; i < n; i++) o.name = `${o.name}<${i}>`; }

function main() {
    const named = new Named();
    numbered(named, 3);
    assert(named.name == "<0><1><2>", "a loop's texts");
    assert(listed([1, -2.5, 300, 0, 1e21, 7]) == "1,-2.5,300,0,1e+21,7" && listed([]) == "" && [1, 22, 333].join("") == "122333", "listed");
    assert(digits(0) == 1 && digits(-2147483648) == 11 && digits(2147483647) == 10, "digits");
    assert(fraction(0.1 + 0.2) == 38 && fraction(1e21) == 10 && fraction(-0) == 2 && fraction(NaN) == 6, "fraction");
    assert(line(7, -3) == "id=7 x=-3 ok" && line(-2147483648, 2147483647) == "id=-2147483648 x=2147483647 ok", "line");
    assert(sum(12, 1.5) == "r=12, x=1.5" && sum(0, -1e-7) == "r=0, x=-1e-7" && sum(-1, Infinity) == "r=-1, x=Infinity", "sum");
    assert(keep(12345) == 5 && kept == "12345" && keep(-9) == 2 && kept == "-9", "kept");
    assert(many(1000) == 19932, "many");
    const whole: s64 = 9007199254740993;
    const widest: u64 = 18446744073709551615;
    const small: u8 = 255;
    assert(whole.toString() == "9007199254740993" && widest.toString() == "18446744073709551615" && small.toString() == "255", "widths");
    // a whole number's digits are counted, then written two for a division (#2572): the ends of each count
    let power: s64 = 1;
    let ones = "";
    for (let d = 1; d <= 18; d++) {
        power = power * 10;
        ones += "9";
        const below: s64 = power - 1;
        assert(below.toString() == ones && power.toString() == "1" + "0".repeat(d) && (-below).toString() == "-" + ones, "digits of 10^" + d);
        const asNumber: number = d <= 15 ? <number>below : 0;
        assert(d > 15 || ("" + asNumber == ones && "" + -asNumber == "-" + ones), "a number of " + d + " digits");
    }

    const most: u64 = 12345678901234567890;
    assert(most.toString() == "12345678901234567890" && (9007199254740991).toString() == "9007199254740991", "the longest");
    assert("" + 1e20 == "100000000000000000000" && "" + -1e21 == "-1e+21" && "" + 0 == "0" && "" + 7 == "7" && "" + -10 == "-10", "numbers");
    assert((1234.5).toString() == "1234.5" && (0.001).toString() == "0.001" && (-99.99).toString() == "-99.99", "fractions");
    assert((255).toString(16) == "ff" && (0.5).toString(2) == "0.1" && (2.50).toString() == "2.5", "radix");
    print("done.");
}
