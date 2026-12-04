// TSLANG 234: a number literal above int32 (an s64 for its size, or a `const` of one) given to `^`, `|`, `&`, `~`, `<<`,
// `>>` is a JavaScript number: ToInt32 of it, as JavaScript's hashes and PRNGs rely on (`x | 0`). It was done in 64
// bits: `0x9e3779b9 ^ 5` was 2654435772, not -1640531524 (USER RULING 2026-12-04: literal operands only; a `u64`/`s64`
// variable keeps 64-bit bitwise math, 00int64_shift_bitwise.ts). Also: two nested `for...of` over one array warned
// "variable .a redeclared".

function main() {
    const k = 0x9e3779b9;
    const big = 3663131626;

    assert(`${0x9e3779b9 ^ 5}` == "-1640531524", "literal ^");
    assert(`${k ^ 5}` == "-1640531524", "const ^");
    assert(`${k | 0}` == "-1640531527", "const | 0");
    assert(`${big | 0}` == "-631835670", "big | 0");
    assert(`${big ^ 0}` == "-631835670", "big ^ 0");
    assert(`${big >>> 0}` == "3663131626", "big >>> 0");
    assert(`${0xFFFFFFFF | 0}` == "-1", "0xFFFFFFFF | 0");
    assert(`${0xFFFFFFFF & 0xFF}` == "255", "0xFFFFFFFF & 0xFF");
    assert(`${k >> 1}` == "-820265764", "const >> 1");
    assert(`${k << 1}` == "1013904242", "const << 1");
    assert(`${0x80000000 >> 0}` == "-2147483648", "0x80000000 >> 0");
    assert(`${k >>> 0}` == "2654435769", "const >>> 0");

    // `~`: folded, and of a const
    assert(`${~0x80000000}` == "2147483647", "~literal");
    assert(`${~k}` == "1640531526", "~const");

    // an int operand on the left was right already, and still is
    let h = 7;
    h ^= 0x9e3779b9;
    assert(`${h}` == "-1640531522", "s32 ^= literal");

    // a 64-bit variable keeps its width; the literal goes to its type
    let m: u64 = 0xFFFFFFFFFF;
    let one: s64 = 1;
    assert(`${m & 0xFF00000000}` == "1095216660480", "u64 & literal");
    assert(`${0xFF00000000 & m}` == "1095216660480", "literal & u64");
    assert(`${m ^ 0x9e3779b9}` == "1096857192006", "u64 ^ literal");
    assert(`${one << 40}` == "1099511627776", "s64 << 40");

    // nested for...of over one array: no warning, the right sum
    const arr = [3, 1, 2];
    let c = 0;
    for (const r of arr) {
        for (const o of arr) {
            c += r * o;
        }
    }

    assert(c == 36, "nested for...of");
    print("done.");
}
