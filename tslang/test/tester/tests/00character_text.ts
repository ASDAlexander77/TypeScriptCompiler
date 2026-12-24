// `s[i]` as a string is one of 256 texts there are, no new string each time (#2445): the same text, length and value as before,
// wherever it goes.
function codeOf(s: string): int { const c: int = s[0]; return c; }
function same(a: string, b: string): boolean { return a == b; }
function isD(s: string, i: int): boolean { return s[i] == "d"; }
function empty(s: string): boolean { return s ? false : true; }
class Holder { text: string; constructor(text: string) { this.text = text; } }

function every() {
    // each byte there is
    for (let code = 1; code < 256; code++) {
        const c = <char>code;
        const text: string = c;
        assert(text.length == 1);
        assert((codeOf(text) & 255) == code);
        const twice = text + text;
        assert(twice.length == 2 && (<int>twice[1] & 255) == code);
        assert(same(text, twice[0]) && !same(text, "") && !same(text, twice));
        assert(!empty(text));
    }

    const zero: string = <char>0;
    assert(zero.length == 0 && zero == "" && empty(zero));
}

function letters(s: string): string[] { const all: string[] = []; for (const c of s) all.push(c); return all; }
function backwards(s: string): string { let r = ""; for (const c of s) r = c + r; return r; }
function count(s: string, w: string): int { let n = 0; for (const c of s) if (c == w) n++; return n; }

function appended(s: string): string {
    // the text itself is never written: it starts another string
    let r: string = s[0];
    for (let i = 1; i < s.length; i++) r += s[i];
    let again: string = s[0];
    again += "!";
    assert(again.length == 2 && s[0] == "h");
    return r;
}

// a character given to a union with a string in it (#2461)
function either(s: string): string | number { return s[0]; }
function orNot(s: string, i: int): string | boolean | undefined { return s[i]; }
function told(u: string | number): string { return typeof u == "string" ? "s" + u : "n"; }

function main() {
    every();
    assert(either("abc") == "a" && orNot("abc", 1) == "b" && told("abc"[2]) == "sc" && told(5) == "n");
    const o: { v: string | number } = { v: "abc"[1] };
    assert(o.v == "b");
    o.v = "abc"[0];
    assert(o.v == "a");
    assert(isD("abcd", 3) && !isD("abcd", 2));
    const all = letters("héllo €😀!");
    assert(all.length == 9);
    assert(all[1] == "é" && all[1].length == 2 && all[6] == "€" && all[7] == "😀" && all[8] == "!");
    assert(backwards("abc€") == "€cba");
    assert(count("a b c", " ") == 2 && count("é€é", "é") == 2);
    assert(appended("hello") == "hello");
    let last = new Holder("");
    for (let i = 0; i < 5; i++) last = new Holder("abcde"[i]);
    assert(last.text == "e");
    let text: any = "xyz"[1];
    assert(text == "y");
    let u: string | number = "xyz"[2];
    assert(u == "z");
    print("done.");
}

main();
