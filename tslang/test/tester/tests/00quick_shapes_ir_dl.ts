// The library's Math functions made instructions (#2448), and a string's character codes read as integers (#2444)
export function low(a: int, b: int): int { return Math.imul(a, b); }
export function zeros(a: int): int { return Math.clz32(a); }
export function whole(a: number): number { return Math.floor(a) + Math.ceil(a) + Math.trunc(a) + Math.round(a) + Math.abs(a) + Math.sqrt(a); }
// what the library calls C for is the intrinsic `**` is: a square is a multiplication (#2490)
export function square(a: number): number { return Math.pow(a, 2); }
export function waves(a: number): number { return Math.sin(a) + Math.cos(a) + Math.exp(a) + Math.log(a) + Math.pow(a, 1.5); }
export function tests(a: number): boolean { return Number.isInteger(a) || Number.isNaN(a) || isNaN(a) || !isFinite(a) || !Number.isFinite(a); }
export function hash(text: string): int {
    let h = 0;
    for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) & 0xffffff;
    return h;
}

export function countSpaces(text: string): number {
    let count = 0;
    for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) == 32) count++;
    return count;
}

// bytes worked out as bytes, sixteen and more at a time (#2473)
export function fillBytes(bytes: Uint8Array, r: int) {
    for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 7 + r) & 255;
}

export function fillKnown(r: int): number {
    const n = 1000;
    const bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) bytes[i] = (i * 7 + r) & 255;
    let h = 0;
    for (let i = 0; i < n; i++) h = (h + bytes[i]) & 0xffffff;
    return h;
}

function filled() {
    // each value against the same worked out in a number
    const bytes = new Uint8Array(1000);
    fillBytes(bytes, 300);
    let sum = 0;
    for (let i = 0; i < 1000; i++) {
        const expected: number = (i * 7 + 300) % 256;
        assert(bytes[i] == expected);
        sum += expected;
    }

    assert(fillKnown(300) == sum);
    // what does not fit a byte is cut the same: products past 32 bits, a minus, bits put together
    const words = new Uint16Array(300);
    for (let i = 0; i < 300; i++) words[i] = (i * 70001 - 5) ^ (i | 3);
    for (let i = 0; i < 300; i++) assert(words[i] == (((i * 70001 - 5) ^ (i | 3)) & 0xffff));
    const small = new Int8Array(300);
    for (let i = 0; i < 300; i++) small[i] = i * i * 3 - i;
    for (let i = 0; i < 300; i++) assert(small[i] == (((i * i * 3 - i) << 24) >> 24));
}

filled();
assert(low(-1, 5) == -5 && zeros(1) == 31);
assert(whole(4) == 22 && tests(5) && !tests(5.5));
assert(square(3) == 9 && square(-1.5) == 2.25 && waves(1) == Math.sin(1) + Math.cos(1) + Math.E + 1);
assert(hash("ab") == 3105);
assert(countSpaces("a b c d e f g h i j k l m n o p q r s t") == 19);
print("done.");
