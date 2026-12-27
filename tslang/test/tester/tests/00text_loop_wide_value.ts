// A loop over the bytes of a text that keeps a 32-bit value - a sum of the codes, a count, the bytes or-ed together to
// see whether one is past ASCII - takes as many bytes a step as fit a vector register, the 32-bit value over several
// registers. It took 4 bytes a step, as many as fit of the widest type (#2592: a text's toUpperCase was 6.9 ms for
// Node's 3, with it 3.8). Exported, so that each keeps a body of its own for the shape test.

export function codes(s: string): int {
    const len: int = s.length;
    let sum: int = 0;
    for (let i: int = 0; i < len; i++) {
        sum += <int>s[i];
    }

    return sum;
}

export function seenBits(s: string): int {
    const len: int = s.length;
    let seen: int = 0;
    for (let i: int = 0; i < len; i++) {
        seen |= <int>s[i];
    }

    return seen;
}

export function spaces(s: string): int {
    const len: int = s.length;
    let count: int = 0;
    for (let i: int = 0; i < len; i++) {
        if (<int>s[i] == 32) {
            count++;
        }
    }

    return count;
}

function main() {
    let text = "";
    for (let i = 0; i < 37; i++) {
        text += "ab c";
    }

    // 37 * (97 + 98 + 32 + 99), a length that is no multiple of 16: the rest is counted too
    assert(codes(text) == 37 * 326);
    assert(codes(text + "~") == 37 * 326 + 126);
    assert(seenBits(text) == (97 | 98 | 32 | 99));
    assert((seenBits(text + "\u00e9") & 0x80) != 0);
    assert(spaces(text) == 37 && spaces("") == 0 && codes("") == 0);

    print("done.");
}

main();
