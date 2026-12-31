// A string keeps room for its hash after its text (#2564, include/TypeScript/StringHash.h): 32 bits at the next
// multiple of 4 from the text's start after the terminator. 0 there is "not found yet"; a literal's is found by the
// compiler, with the steps of the default library's HashHelpers.hashCodeBinary - repeated here, so that the two
// cannot part unseen. Everything that makes a string, or gives one a length, leaves 0.

function hashOf(key: string): int {
    const size: index = key.length;
    let hashValue: u64 = 0xCBF29CE484222325 ^ (<u64>size * 0x9E3779B97F4A7C15);

    const words: Reference<u64> = Ref(key[0]);
    const count8 = size >> 3;
    for (let offset = 0; offset < count8; offset++) {
        hashValue = (hashValue ^ Deref(words[offset])) * 0x9E3779B97F4A7C15;
        hashValue = hashValue ^ (hashValue >> 32);
    }

    const at = count8 << 3;
    const left = size - at;
    if (left > 0) {
        const bytes: Reference<u8> = Ref(key[0]);
        let last: u64;
        if (left >= 4) {
            const end = size - 4;
            const low: u32 = <u32>Deref(bytes[at]) | (<u32>Deref(bytes[at + 1]) << 8) | (<u32>Deref(bytes[at + 2]) << 16)
                | (<u32>Deref(bytes[at + 3]) << 24);
            const high: u32 = <u32>Deref(bytes[end]) | (<u32>Deref(bytes[end + 1]) << 8) | (<u32>Deref(bytes[end + 2]) << 16)
                | (<u32>Deref(bytes[end + 3]) << 24);
            last = <u64>low | (<u64>high << 32);
        }
        else {
            last = (<u64>Deref(bytes[at]) << 16) | (<u64>Deref(bytes[at + (left >> 1)]) << 8) | <u64>Deref(bytes[size - 1]);
        }

        hashValue = (hashValue ^ last) * 0x9E3779B97F4A7C15;
        hashValue = hashValue ^ (hashValue >> 32);
    }

    const hash = <int>hashValue;
    return hash == 0 ? 1 : hash;
}

function kept(key: string): int {
    const text: Reference<int> = Ref(key[0]);
    return Deref(text[(key.length + 4) >> 2]);
}

function keep(key: string, hash: int) {
    const text: Reference<int> = Ref(key[0]);
    Deref(text[(key.length + 4) >> 2]) = hash;
}

function literal(key: string) {
    assert(kept(key) == hashOf(key), "a literal's hash is the text's");
}

function fresh(key: string, expected: string) {
    assert(key == expected, "the text");
    assert(key.length == expected.length, "the length");
    assert(kept(key) == 0, "a new text has no hash yet");
    // the room is the string's own: kept, and read back
    keep(key, hashOf(key));
    assert(kept(key) == hashOf(expected), "the hash is kept");
    assert(key == expected, "the text is as it was");
}

class Named {
    name = "field";
}

function main() {
    // literals of every length up to past two words, the empty one too
    literal("");
    literal("a");
    literal("ab");
    literal("abc");
    literal("abcd");
    literal("abcde");
    literal("abcdef");
    literal("abcdefg");
    literal("abcdefgh");
    literal("abcdefghi");
    literal("a-longer-key-of-text, over several words");
    literal("при\u0432ет");
    literal(new Named().name);

    let n = 12;
    let f = 1.5;
    let a = "abc";

    // made while the program runs: no hash, and room for one
    fresh("ab" + a[2], "abc");
    fresh(a + a, "abcabc");
    fresh(a + a + a + a + a, "abcabcabcabcabc");
    fresh("k" + n, "k12");
    fresh(`${n}`, "12");
    fresh(`${n}-${f}-${a}`, "12-1.5-abc");
    fresh("" + f, "1.5");
    fresh(a + true, "abctrue");

    // a text made longer in place is another text: its hash goes
    for (let length = 1; length < 40; length++) {
        let grown = "";
        let expected = "";
        for (let i = 0; i < length; i++) {
            grown += "x";
            keep(grown, hashOf(grown));
        }

        for (let i = 0; i < length; i++) {
            expected = expected + "x";
        }

        grown += "y";
        fresh(grown, expected + "y");
    }

    // ...in a field too
    const named = new Named();
    named.name += "s";
    assert(named.name == "fields");
    assert(kept(named.name) == 0 || kept(named.name) == hashOf("fields"), "no hash of the shorter text");
    for (let i = 0; i < 20; i++) {
        keep(named.name, hashOf(named.name));
        named.name += i;
        assert(kept(named.name) == 0, "appended to in place: no hash");
    }

    assert(named.name == "fields012345678910111213141516171819");

    print("done.");
}

main();
