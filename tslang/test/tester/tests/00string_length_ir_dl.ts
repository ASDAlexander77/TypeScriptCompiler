// The loops string-length-ir.cmake looks at with the default library: a length found once, and a character read with no
// call of the library's charCodeAt.

export function readCodes(s: string): number {
    let n: number = 0;
    for (let i = 0; i < s.length; i++) n += s.charCodeAt(i);
    return n;
}

// outside of the text it is still NaN
export function readPast(s: string): number {
    let n: number = 0;
    for (let i = -1; i <= s.length; i++) {
        if (isNaN(s.charCodeAt(i))) n += 1000;
        else n += s.charCodeAt(i);
    }

    return n;
}

// a string that grows while it is read
function grown(n: int): number {
    let s = "a";
    let total: number = 0;
    for (let i = 0; i < n; i++) {
        total += s.charCodeAt(s.length - 1);
        s += i % 2 == 0 ? "b" : "c";
    }

    return total;
}

// in a function that lets go of a string when a call throws
function caught(s: string): number {
    const parts = [s + "x"];
    try {
        return parts[0].charCodeAt(s.length);
    } catch (e) {
        return -1;
    }
}

function main() {
    assert(grown(5) == 491, "codes of a string that grows");
    assert(caught("abc") == 120, "a code read in a try");
    assert(readCodes("abc") == 294, "codes");
    assert(readCodes("") == 0, "codes of nothing");
    assert(readPast("abc") == 2294, "past the ends");
    assert(readPast("") == 2000, "past the ends of nothing");
    print("done.");
}
