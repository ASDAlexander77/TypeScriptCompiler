// The library's Math functions and tests of a number that are made instructions (#2448), and a string read by index in a
// loop (#2444): what Node gives
function check(name: string, value: number, expected: number) {
    const isSame = expected !== expected ? value !== value : value === expected && 1 / value === 1 / expected;
    if (!isSame) console.log(name, value, expected);
    assert(isSame, name);
}

const values = [0, -0.0, 0.5, -0.5, 0.49999999999999994, 1.5, -1.5, 2.5, -2.5, 2.9, -2.9, 1e10, -1e10, 4294967295, 4294967296,
    2147483648, -2147483649, 4503599627370497, 1e300, 1 / 0, -1 / 0, 0 / 0];
const floors = [0, -0.0, 0, -1, 0, 1, -2, 2, -3, 2, -3, 1e10, -1e10, 4294967295, 4294967296, 2147483648, -2147483649, 4503599627370497, 1e300, 1 / 0, -1 / 0, 0 / 0];
const ceils = [0, -0.0, 1, -0.0, 1, 2, -1, 3, -2, 3, -2, 1e10, -1e10, 4294967295, 4294967296, 2147483648, -2147483649, 4503599627370497, 1e300, 1 / 0, -1 / 0, 0 / 0];
const rounds = [0, -0.0, 1, -0.0, 0, 2, -1, 3, -2, 3, -3, 1e10, -1e10, 4294967295, 4294967296, 2147483648, -2147483649, 4503599627370497, 1e300, 1 / 0, -1 / 0, 0 / 0];
const truncs = [0, -0.0, 0, -0.0, 0, 1, -1, 2, -2, 2, -2, 1e10, -1e10, 4294967295, 4294967296, 2147483648, -2147483649, 4503599627370497, 1e300, 1 / 0, -1 / 0, 0 / 0];
const zeros = [32, 32, 32, 32, 32, 31, 0, 30, 0, 30, 0, 1, 0, 0, 32, 0, 1, 31, 32, 32, 32, 32];
const triples = [0, 0, 0, 0, 0, 3, -3, 6, -6, 6, -6, -64771072, 64771072, -3, 0, -2147483648, 2147483645, 3, 0, 0, 0, 0];

for (let i = 0; i < values.length; i++) {
    const v = values[i];
    check("floor", Math.floor(v), floors[i]);
    check("ceil", Math.ceil(v), ceils[i]);
    check("round", Math.round(v), rounds[i]);
    check("trunc", Math.trunc(v), truncs[i]);
    check("clz32", Math.clz32(v), zeros[i]);
    check("imul", Math.imul(v, 3), triples[i]);
    check("abs", Math.abs(v), v < 0 || 1 / v < 0 ? -v : v);
    assert(Number.isNaN(v) == (i == 21) && isNaN(v) == (i == 21));
    assert(Number.isFinite(v) == (i < 19) && isFinite(v) == (i < 19));
}

check("sqrt", Math.sqrt(9), 3);
check("sqrt", Math.sqrt(-1), 0 / 0);
// what the library calls C for (#2490)
for (let i = 0; i < values.length; i++) {
    const v = values[i];
    check("pow 2", Math.pow(v, 2), v * v);
    check("pow 1", Math.pow(v, 1), v);
    check("pow 0", Math.pow(v, 0), 1);
    check("pow -1", Math.pow(v, -1), 1 / v);
    check("pow as **", Math.pow(v, 3), v ** 3);
    check("pow half", Math.pow(v, 0.5), v ** 0.5);
}

check("pow", Math.pow(2, 10), 1024);
check("pow", Math.pow(2, -2), 0.25);
check("pow", Math.pow(-8, 1 / 3), 0 / 0);
check("pow", Math.pow(0, -1), 1 / 0);
check("sin", Math.sin(0), 0);
check("sin", Math.sin(-0.0), -0.0);
check("cos", Math.cos(0), 1);
check("exp", Math.exp(0), 1);
check("exp", Math.exp(-1 / 0), 0);
check("log", Math.log(1), 0);
check("log", Math.log(0), -1 / 0);
check("log", Math.log(-1), 0 / 0);
const angles = [0.5, 1, 2, 3.5, -4];
let waves = 0;
for (let i = 0; i < angles.length; i++) waves += Math.sin(angles[i]) * Math.sin(angles[i]) + Math.cos(angles[i]) * Math.cos(angles[i]);
assert(Math.abs(waves - 5) < 1e-12);
assert(Math.abs(Math.log(Math.exp(3)) - 3) < 1e-12);
check("sign", Math.sign(-7.5), -1);
check("sign", Math.sign(3), 1);
check("sign", Math.sign(0), 0);
check("fround", Math.fround(0.1), 0.10000000149011612);
assert(Number.isInteger(5) && !Number.isInteger(5.5) && Number.isInteger(-3) && !Number.isInteger(1 / 0) && !Number.isInteger(0 / 0));
assert(Math.imul(0xffffffff, 5) == -5 && Math.imul(16777619, 2166136261) == 84696351);

// named as a value it is the library's own function still
const halves = [0.5, 1.5, -1.5];
const down = halves.map(v => Math.floor(v));
assert(down[0] == 0 && down[1] == 1 && down[2] == -2);

// an int counted up by a `number`
let bits = 0;
for (let i = 0; i < 1000; i++) bits += Math.clz32(i);
assert(bits == 23023);

const text = "the quick brown fox, the lazy dog";
let hash = 0;
let vowels = 0;
for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    hash = (hash * 31 + c) & 0xffffff;
    if (c == 111) vowels++;
}

assert(vowels == 3 && hash == 2346582);
assert(Number.isNaN(text.charCodeAt(-1)) && Number.isNaN(text.charCodeAt(text.length)));
let past = 0;
for (let i = -3; i < text.length + 3; i++) if (Number.isNaN(text.charCodeAt(i))) past++;
assert(past == 6);
let none = "";
for (let i = 0; i < none.length; i++) past++;
assert(past == 6);

print("done.");
