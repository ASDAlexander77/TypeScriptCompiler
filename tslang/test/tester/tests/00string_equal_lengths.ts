// Two texts of the same length are compared by words: up to 63 characters by two words of 4, 8, 16 or 32 bytes, of
// which the last may go over the first again; longer ones by memcmp (#2465, #2564). Every length up to past 130, a
// difference at every place, and texts that are one the start of the other.

function make(length: int, other: int): string {
    let text = "";
    for (let i = 0; i < length; i++) {
        text += i == other ? "#" : "abcdefghijklmnopqrstuvwxyz"[i % 26];
    }

    return text;
}

export function same(a: string, b: string): boolean {
    return a == b;
}

function main() {
    let compared = 0;
    for (let length = 0; length < 134; length++) {
        const text = make(length, -1);
        const again = make(length, -1);
        assert(same(text, again), "two texts of the same characters");
        assert(same(again, text), "the other way round");
        assert(!(text != again), "not unequal");
        assert(same(text, text), "itself");

        // one character apart, at every place
        for (let at = 0; at < length; at++) {
            const other = make(length, at);
            assert(!same(text, other), "a character apart");
            assert(!same(other, text), "a character apart, the other way round");
            assert(text != other, "unequal");
            compared++;
        }

        // one longer than the other
        const longer = text + "a";
        assert(!same(text, longer) && !same(longer, text), "the start of a longer one");
        const longest = text + make(40, -1);
        assert(!same(text, longest) && !same(longest, text), "the start of a much longer one");
    }

    assert(compared == 8911);

    // against literals of the lengths where the words change
    assert(make(15, -1) == "abcdefghijklmno" && make(15, 14) != "abcdefghijklmno");
    assert(make(16, -1) == "abcdefghijklmnop" && make(16, 15) != "abcdefghijklmnop" && make(16, 0) != "abcdefghijklmnop");
    assert(make(31, -1) == "abcdefghijklmnopqrstuvwxyzabcde" && make(31, 30) != "abcdefghijklmnopqrstuvwxyzabcde");
    assert(make(32, -1) == "abcdefghijklmnopqrstuvwxyzabcdef" && make(32, 16) != "abcdefghijklmnopqrstuvwxyzabcdef");
    assert(make(63, -1) == "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijk");
    assert(make(63, 62) != "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijk");
    assert(make(64, -1) == "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijkl");
    assert(make(64, 63) != "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijkl");

    print("done.");
}

main();
