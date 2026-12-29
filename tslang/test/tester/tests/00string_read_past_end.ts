// A character read past the end of a string, or below zero, is undefined (#2699): it was the byte that happened to be there.
const s = "abc";
let past = 5, below = -1, end = 3, far = 1000000;

assert(s[past] === undefined && s[below] === undefined && s[end] === undefined && s[far] === undefined);
assert(undefined === s[past] && s[past] == null && s[past] == undefined);
assert(!(s[past] !== undefined) && !(s[past] != null));
assert(s[1] !== undefined && s[1] != null && s[1] == "b");
assert(""[0] === undefined);

// the loop that ends where the string does
let n = 0;
while (s[n] !== undefined) n++;
assert(n == 3);
let m = 0;
while (s[m]) m++;
assert(m == 3);

// in a const, in `??` and `||`, in a switch
const c = s[past];
assert(c === undefined);
const b = s[1];
assert(b !== undefined && b == "b");
assert((s[past] ?? "none") == "none" && (s[0] ?? "none") == "a" && (s[past] || "or") == "or");
let seen = "";
switch (s[past]) { case "a": seen = "a"; break; case undefined: seen = "undefined"; break; default: seen = "other"; }
assert(seen == "undefined");
assert(typeof s[past] == "undefined" && typeof s[0] == "string");

// its text
assert(`${s[past]}` == "undefined" && "x" + s[past] == "xundefined" && "x" + s[0] == "xa" && `${s[2]}` == "c");

// given to a place that holds undefined
const d: string | undefined = s[past];
assert(d === undefined);
const e: string | undefined = s[2];
assert(e === "c");
function at(text: string, index: number): string | undefined { return text[index]; }
assert(at("ab", 7) === undefined && at("ab", 1) === "b");
const boxed: any = s[past];
assert(boxed === undefined);
const boxedThere: any = s[0];
assert(boxedThere == "a");

const maybe: string | undefined = "ab";
assert(maybe?.[past] === undefined && maybe?.[1] === "b" && (maybe?.[past] ?? "none") == "none");

// in a function, and captured
function held(text: string, index: number) {
    const ch = text[index];
    const isThere = () => ch !== undefined;
    return ch !== undefined && isThere() ? ch + "!" : "nothing";
}
assert(held("ab", 1) == "b!" && held("ab", 2) == "nothing");

// one that is a character or null
class Reader {
    at = 0;
    ch: string | null;
    constructor(public text: string) { this.ch = text.length > 0 ? text[0] : null; }
    next() { this.at++; this.ch = this.at < this.text.length ? this.text[this.at] : null; }
}
const reader = new Reader("ab");
assert(reader.ch === "a");
reader.next();
assert(reader.ch === "b");
reader.next();
assert(reader.ch === null);

// a made string
function twice(text: string) { return text + text; }
const made = twice("xy");
assert(made[4] === undefined && made[3] === "y");

function pairs(text: string) {
    let out = "";
    for (let i = 0; i < text.length; i++) {
        const next = text[i + 1];
        out += text[i] + (next === undefined ? "." : next);
    }
    return out;
}
assert(pairs("abc") == "abbcc.");
print("done.");
