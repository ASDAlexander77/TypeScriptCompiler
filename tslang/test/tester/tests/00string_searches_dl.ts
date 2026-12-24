// startsWith and endsWith made in place (#2450): the library's answers, for every place and length. And a string read from a
// variable, which -mm=rc held around each call (#2454), changed while it is read.
const words: string[] = ["", "g", "a", "ga", "gab", "bag", "gabgab", "é", "€uro", "abcdefghijklmnopqrstuvwxyz"];

// what they give, a character at a time
function startsSlow(t: string, w: string, at: int): boolean {
    if (at < 0) at = 0;
    if (at + w.length > t.length) return false;
    for (let i = 0; i < w.length; i++) if (t[at + i] != w[i]) return false;
    return true;
}
function endsSlow(t: string, w: string, end: int): boolean {
    if (end > t.length) end = t.length;
    if (end < 0) end = 0;
    return w.length <= end && startsSlow(t, w, end - w.length);
}

export function startsGa(w: string): boolean { return w.startsWith("ga"); }
export function endsAb(w: string): boolean { return w.endsWith("ab"); }

function every() {
    for (const t of words) for (const w of words) {
        assert(t.startsWith(w) == startsSlow(t, w, 0));
        assert(t.endsWith(w) == endsSlow(t, w, t.length));
        for (let at = -2; at < 9; at++) {
            assert(t.startsWith(w, at) == startsSlow(t, w, at), t + " starts " + w);
            assert(t.endsWith(w, at) == endsSlow(t, w, at), t + " ends " + w);
        }
    }
    for (const w of words) {
        assert(startsGa(w) == startsSlow(w, "ga", 0) && endsAb(w) == endsSlow(w, "ab", w.length));
        assert(w.startsWith("") && w.endsWith(""));
    }
    // a string not filled to its length is its text
    let part = "ga"; part = part + "b"; part.length = 20;
    assert("gab".startsWith(part) && !"ga".startsWith(part) && !"gax".startsWith(part));
}

let text = "";
export function countD(): int { let n = 0; for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) == 100) n++; return n; }
function changing(): int {
    let sum = 0;
    for (let i = 0; i < 50; i++) {
        text = "x" + i;
        const old = text;
        sum += <int>text.charCodeAt(1);
        if (text.startsWith("x1")) text = "y" + i;
        assert(old.indexOf("x") == 0 && old.length > 1);
    }
    return sum;
}
function fresh(): int { let n = 0; for (let i = 0; i < 100; i++) { if (("a" + i).charCodeAt(1) == 49) n++; if (("a" + i).startsWith("a2")) n++; if (("a" + i).includes("3")) n++; } return n; }

function caught(): int { try { const w = "ga" + text.length; if (w.startsWith("ga")) throw w; } catch (e: any) { return 1; } return 0; }

function main() {
    every();
    text = "abcd"; text = text + text;
    assert(countD() == 2);
    assert(changing() == 2545);
    assert(fresh() == 11 + 11 + 19);
    assert(caught() == 1);
    print("done.");
}

main();
