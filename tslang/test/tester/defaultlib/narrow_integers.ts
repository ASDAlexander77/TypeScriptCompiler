// Two integers of 8 or 16 bits - elements of a Uint8Array, Int8Array, Int16Array, Uint16Array - are numbers to an
// operator, as in JavaScript: they were added and multiplied in their own width, so the bytes 200 + 100 were 44
// (#2546). Values as Node gives them.
function average(a: Uint8Array, b: Uint8Array, o: Uint8Array) {
    for (let i = 0; i < a.length; i++) o[i] = (a[i] + b[i] + 1) >> 1;
}

function main() {
    const a = new Uint8Array(2), b = new Uint8Array(2), o = new Uint8Array(2);
    a[0] = 200; b[0] = 100; a[1] = 3; b[1] = 255;
    const s = a[0] + b[0];
    assert(s == 300, "u8 + u8");
    assert(((a[0] + b[0] + 1) >> 1) == 150, "average");
    assert(a[0] * b[0] == 20000, "u8 * u8");
    assert(a[0] - b[0] - 150 == -50, "u8 - u8");
    assert(-a[0] == -200, "-u8");
    assert(~a[0] == -201, "~u8");
    assert(a[0] / b[0] == 2 && a[0] % b[0] == 0, "u8 / %");
    assert(a[0] ** a[1] == 8000000, "u8 ** u8");
    assert((a[0] & b[0]) == 64 && (a[0] | b[0]) == 236 && (a[0] ^ b[0]) == 172, "bits");
    assert((a[0] >> a[1]) == 25 && (a[0] >>> a[1]) == 25 && (a[0] << a[1]) == 1600, "shifts");

    average(a, b, o);
    assert(o[0] == 150 && o[1] == 129, "average in a loop");

    // a store keeps the element's width
    o[0] = a[0] + b[0];
    assert(o[0] == 44, "stored");
    a[0] += b[0];
    assert(a[0] == 44, "compound");

    const c = new Int16Array(1);
    c[0] = 30000;
    assert(c[0] + c[0] == 60000 && c[0] * 4 == 120000 && c[0] * c[0] == 900000000, "s16");

    const u = new Uint16Array(1);
    u[0] = 65535;
    assert(u[0] + u[0] == 131070 && u[0] * u[0] == 4294836225 && u[0] - u[0] - 1 == -1, "u16");

    const d = new Int8Array(2);
    d[0] = -100; d[1] = 3;
    assert(d[0] + d[0] == -200 && d[0] - d[0] - d[0] == 100 && d[0] * d[0] == 10000, "s8");
    assert((d[0] >>> d[1]) == 536870899 && (d[0] >> d[1]) == -13, "s8 shifts");

    const x: u8 = 250;
    const y: u8 = 10;
    assert(x + y == 260, "u8 variables");

    print("done.");
}
