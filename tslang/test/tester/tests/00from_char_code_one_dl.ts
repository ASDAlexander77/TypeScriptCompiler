// `String.fromCharCode(code)` of one code (#2566): a character of the text where the code is below 128 - no array of
// codes made for the call, no string of one character made by it - and the library's function for the others.
export function letters(n: int): string {
    let s = "";
    for (let i = 0; i < n; i++) s += String.fromCharCode(97 + (i % 26));
    return s;
}

export function every(n: int): string {
    let s = "";
    for (let i = 1; i < n; i++) s += String.fromCharCode(i);
    return s;
}

function shadow(): string {
    const String = { fromCharCode(x: number) { return "local" + x; } };
    return String.fromCharCode(65);
}

function* made() {
    yield String.fromCharCode(71);
    yield String.fromCharCode(0x263A);
}

function last(a: number[]): number {
    return a.pop()!;
}

function main() {
    assert(letters(0) == "" && letters(3) == "abc" && letters(28) == "abcdefghijklmnopqrstuvwxyzab", "letters");
    // 127 of one byte, 172 of two
    const all = every(300);
    assert(all.length == 127 + 2 * 172 && all.charCodeAt(64) == 65 && all.substring(126, 129) == "\x7F\x80", "every");

    const x: number = 97.9;
    const wide = 65536 + 66;
    const negative = -1;
    assert(String.fromCharCode(x) == "a" && String.fromCharCode(wide) == "B", "a number, a code past 16 bits");
    assert(String.fromCharCode(negative) == "\uFFFF" && String.fromCharCode(127).length == 1 && String.fromCharCode(128).length == 2, "edges");
    assert(String.fromCharCode(0xD83D, 0xDE00) == "😀" && String.fromCharCode() == "" && String.fromCharCode(72, 105) == "Hi", "other counts");

    // the code is computed once
    const a = [66, 67];
    assert(String.fromCharCode(last(a)) + String.fromCharCode(last(a)) == "CB" && a.length == 0, "once");
    assert(shadow() == "local65", "a String of the program's");

    let both = "";
    for (const g of made()) both += g;
    assert(both == "G☺", "in a generator");

    const codes = [72, 105];
    assert(String.fromCharCode(...codes) == "Hi" && [65, 66].map(c => String.fromCharCode(c)).join("") == "AB", "spread, callback");
    assert((String.fromCharCode(65) == "A" ? "yes" : "no") == "yes" && `${String.fromCharCode(66)}!` == "B!", "in expressions");
    print("done.");
}
