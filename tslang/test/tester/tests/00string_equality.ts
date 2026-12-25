// Two strings are equal when they are as long and hold the same characters: compared by the stored length first (#2443),
// and copied piece by piece without a call (#2446)
function join(a: string, b: string): string { return a + b; }
function same(a: any, b: any): boolean { return a === b; }
function loose(a: any, b: any): boolean { return a == b; }

// texts of each length up to 40, alike and with one other character at each place (#2465: short ones by the word)
function eachLength() {
    const letters = "abcdefghijklmnopqrstuvwxyzabcdefghijklmnop";
    for (let length = 0; length <= 40; length++) {
        let one = "";
        let other = "";
        for (let i = 0; i < length; i++) { one += letters[i]; other += letters[i]; }
        assert(one == other && same(one, other));
        assert(one != other + "x" && one + "x" != other);
        for (let at = 0; at < length; at++) {
            let changed = "";
            for (let i = 0; i < length; i++) changed += i == at ? "#" : letters[i];
            assert(changed.length == length && one != changed && changed != one && !same(one, changed));
        }
    }

    // longer than its text is the text up to its end
    let part = "key";
    part += "12";
    part.length = 30;
    let whole = "key1";
    whole += "2";
    assert(part == whole && whole == part);
}
eachLength();

function rank(word: string): number {
    switch (word) {
        case "": return 0;
        case "a": return 1;
        case "alpha": return 2;
        case "alphb": return 3;
        case "a longer text than a word or two": return 4;
        case "a longer text than a word or twp": return 5;
        default: return -1;
    }
}

const words = ["", "a", "alpha", "alphb", "a longer text than a word or two", "a longer text than a word or twp"];
for (let i = 0; i < words.length; i++) {
    const w = words[i];
    assert(rank(w) == i);
    // made at run time, so another block of memory
    for (let cut = 0; cut <= w.length; cut++) {
        let left = "";
        let right = "";
        for (let k = 0; k < w.length; k++) {
            if (k < cut) left += w[k]; else right += w[k];
        }

        const made = join(left, right);
        assert(made.length == w.length);
        assert(made === w && made == w && !(made !== w) && !(made != w));
        assert(rank(made) == i);
        assert(same(made, w) && loose(made, w));
        assert(!(made < w) && made <= w && made >= w);
    }

    for (let j = 0; j < words.length; j++) {
        assert((words[j] === w) == (i == j));
        assert((words[j] !== w) == (i != j));
        assert(same(words[j], w) == (i == j));
    }
}

// a literal of each length, told from a text that differs in one character, whichever it is
function lengthOf(text: string): number {
    switch (text) {
        case "a": return 1;
        case "ab": return 2;
        case "abc": return 3;
        case "abcd": return 4;
        case "abcde": return 5;
        case "abcdef": return 6;
        case "abcdefg": return 7;
        case "abcdefgh": return 8;
        case "abcdefghi": return 9;
        case "abcdefghij": return 10;
        case "abcdefghijk": return 11;
        case "abcdefghijkl": return 12;
        case "abcdefghijklm": return 13;
        case "abcdefghijklmn": return 14;
        case "abcdefghijklmno": return 15;
        case "abcdefghijklmnop": return 16;
        case "abcdefghijklmnopq": return 17;
        case "abcdefghijklmnopqr": return 18;
    }

    return 0;
}

const letters = "abcdefghijklmnopqr";
for (let n = 1; n <= letters.length; n++) {
    let text = "";
    for (let k = 0; k < n; k++) text += letters[k];
    assert(lengthOf(text) == n);
    for (let wrong = 0; wrong < n; wrong++) {
        let other = "";
        for (let k = 0; k < n; k++) other += k == wrong ? "#" : letters[k];
        assert(lengthOf(other) == 0);
    }
}

// a string made longer and not filled is the text up to its end
for (let n = 1; n <= letters.length; n++) {
    let text = "";
    for (let k = 0; k < n; k++) text += letters[k];
    let longer = text;
    longer.length = 40;
    let longest = text;
    longest.length = 100;
    const other = join(text, "z");
    assert(lengthOf(longer) == n);
    assert(longer === text && text === longer && longer === longest && longest === longer);
    assert(longer !== other && other !== longer && longer !== "" && !same(longer, other) && same(longer, text));
}

// one a part of the other, and with characters past ASCII
assert(rank("alph") == -1 && rank("alphaa") == -1 && rank("b") == -1);
assert("é" !== "è" && join("é", "è") === "éè");

const none: string | null = null;
const missing: string | undefined = undefined;
const empty = join("", "");
assert(none !== "" && missing !== "" && empty === "");
assert(none === null && missing === undefined && none != empty);

// a type's name, a union told apart by a string
type Shape = { kind: "circle"; r: number } | { kind: "square"; side: number };
function area(s: Shape): number { return s.kind === "circle" ? 3 * s.r * s.r : s.side * s.side; }
assert(area({ kind: "circle", r: 2 }) == 12 && area({ kind: "square", side: 3 }) == 9);

function kindOf(v: any): string {
    if (typeof v == "number") return "n";
    if (typeof v == "string") return "s";
    if (typeof v == "boolean") return "b";
    return "o";
}

assert(kindOf(1.5) == "n" && kindOf("x") == "s" && kindOf(true) == "b");
assert(loose("12", 12) && !loose("12", 13) && !same("12", 12) && !loose("a", 1));

// boxes that no one keeps (#2451): what they hold, not one box for two
function add(a: any, b: any): number { return <number>a + <number>b; }
let total: number = 0;
for (let i = 0; i < 1000; i++) total = add(total, i);
assert(total == 499500);

class P { constructor(public a: number) {} }
const kept: P[] = [];
for (let i = 0; i < 100; i++) { const q = new P(-i); if (q.a <= 0) kept.push(new P(i)); }
for (let i = 0; i < 100; i++) assert(kept[i].a == i);

const x: number[] = [];
const y: number[] = [];
x.push(1);
y.push(2);
assert(x[0] == 1 && y[0] == 2 && x.length == 1);

// a literal of two characters is compared byte by byte, and a `switch` over such cases is one switch over the first
// byte (#2467): the text itself, a shorter one, a longer one that starts with it, and an empty one
type Figure = { kind: "sq"; s: number } | { kind: "re"; w: number; h: number } | { kind: "sx"; s: number };
function figureArea(f: Figure): number {
    switch (f.kind) {
        case "sq": return f.s * f.s;
        case "re": return f.w * f.h;
        case "sx": return -f.s;
    }
}

assert(figureArea({ kind: "sq", s: 3 }) == 9 && figureArea({ kind: "re", w: 2, h: 5 }) == 10 && figureArea({ kind: "sx", s: 4 }) == -4);

function two(text: string): int {
    switch (text) {
        case "sq": return 1;
        case "re": return 2;
        case "s": return 3;
        case "sqr": return 4;
        case "": return 5;
        case "rf": return 6;
    }

    return 0;
}

assert(two(join("s", "q")) == 1 && two(join("r", "e")) == 2 && two(join("s", "")) == 3 && two(join("sq", "r")) == 4);
assert(two(join("", "")) == 5 && two(join("r", "f")) == 6 && two(join("q", "s")) == 0 && two(join("sq", "rt")) == 0);
assert(two(join("S", "q")) == 0 && two(join("r", "")) == 0 && two(join("re", "re")) == 0);
assert(join("o", "k") == "ok" && join("o", "") != "ok" && join("ok", "k") != "ok" && join("", "") != "ok" && "ok" == join("o", "k"));
// (longer than its text is the text up to its end)
function stretchedTwo() {
    let stretched = "o";
    stretched += "k";
    stretched.length = 30;
    assert(stretched == "ok" && two(stretched) == 0);
    let stretchedCase = "s";
    stretchedCase += "q";
    stretchedCase.length = 30;
    assert(two(stretchedCase) == 1);
}

stretchedTwo();
const twoOrNone: string | null = join("n", "o");
assert(twoOrNone === "no" && none !== "no" && missing !== "no");

print("done.");
