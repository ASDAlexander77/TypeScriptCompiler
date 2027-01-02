// An array converted for a call, a `string[]` given for a `(string | number)[]` parameter: the texts copied into it are its own,
// given back with it (#3097), and a function that keeps or hands on the array keeps them
class Box { kept: (string | number)[] = []; keep(x: (string | number)[]) { this.kept = x; } }
function size(xs: (string | number)[]): number { return xs.length; }
function first(xs: (string | number)[]): string | number { return xs[0]; }
function joined(xs: (string | number)[]): string { let s = ""; for (const x of xs) s += x + ";"; return s; }
function twice(xs: (string | number)[], ys: (string | number)[]): string { return joined(xs) + joined(ys); }
function optional(xs: (string | undefined)[]): number { let n = 0; for (const x of xs) n += x ? x.length : 0; return n; }

function main() {
    let n = 0;
    const box = new Box();
    for (let i = 0; i < 200; i++) {
        const words: string[] = ["word" + i, "b" + i];
        n += size(words) + optional(words);
        assert(first(words) == "word" + i, "an element handed out");
        assert(twice(words, words) == joined(words) + joined(words), "given twice");
        box.keep(words);
        assert(joined(box.kept) == "word" + i + ";b" + i + ";", "kept");
        assert(words[0] == "word" + i && words[1] == "b" + i, "the one it was made from");
    }

    assert(joined(box.kept) == "word199;b199;", "kept after the loop");
    print(n);
    print("done.");
}

main();
