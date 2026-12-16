// #1574: a literal of one character given to a `char` is that character; it was the low byte of the text's address
let g: char = 'g';

class Holder {
    c: char = 'c';
    d: char;
    constructor() { this.d = 'd'; }
}

function same(c: char, s: string): boolean { return `${c}` == s; }

function unboxed(x: any): char { return <char>x; }

function main() {
    const ch: char = 'a';
    assert(`${ch}` == "a" && ch == 'a' && ch + "x" == "ax", "a const");
    assert(same('b', "b") && same(g, "g"), "an argument, a global");
    const h = new Holder();
    assert(same(h.c, "c") && same(h.d, "d"), "a field");
    let v: char = "xyz"[1];
    assert(same(v, "y"), "a string's");
    v = 'z';
    assert(same(v, "z"), "assigned");
    const list: char[] = ['p', 'q'];
    assert(list.length == 2 && same(list[1], "q"), "an array");
    const u: char | number = 'c';
    assert(`${u}` == "c", "a union");
    assert(same(unboxed("k"), "k"), "out of an any");
    print("done.");
}
