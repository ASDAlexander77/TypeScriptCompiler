// A string keeps its length in front of its text (#2424): every way of making one stores it, and `.length` reads it.
// The text still ends with a zero byte, so a C function finds the same length.
declare function strlen(s: Ref<char>): index;

function check(s: string, expected: number, name: string) {
    const stored: number = s.length;
    const measured: number = strlen(s);
    if (stored != expected || measured != expected) print(name, stored, measured, expected);
    assert(stored == expected && measured == expected, "the stored length is the text's");
}

class Named {
    text: string = "field";
    toString(): string { return this.text + "!"; }
}

function join(a: string, b: string): string { return a + b; }
function maybe(yes: boolean): string | null { return yes ? "given" : null; }

function made(n: number, i: int, b: boolean, c: char) {
    check("", 0, "empty");
    check("literal", 7, "literal");
    check(join("abc", "de"), 5, "+");
    check(`${n}|${i}|${b}`, 14, "template");
    check("" + n, 5, "number");
    check("" + 1e21, 5, "big number");
    check("" + 0.1, 3, "fraction");
    check("" + i, 3, "integer");
    check("" + b, 4, "boolean");
    check(<string>c, 1, "character");
    check(<string><char>0, 0, "zero character");
    check(typeof n, 6, "typeof");
    check(new Named().toString(), 6, "method");
    check(maybe(true) ?? "none", 5, "union");
    check(maybe(false) ?? "none", 4, "default");
    const boxed: any = join("bo", "xed");
    check(<string>boxed, 5, "any");
}

function appended() {
    let s = "";
    for (let i = 0; i < 300; i++) {
        s += "xy";
        assert(s.length == (i + 1) * 2, "after an append");
    }

    check(s, 600, "appended");
    s += s;
    check(s, 1200, "appended to itself");
    const kept = s;
    s += "z";
    check(kept, 1200, "kept");
    check(s, 1201, "appended after it was kept");
}

function resized() {
    let s = join("abc", "def");
    s.length = 4;
    check(s, 3, "shorter");
    s.length = 1;
    check(s, 0, "none");
    s.length = 0;
    check(s, 0, "no room");
    s = join("ab", "c");
    const other = s;
    s.length = 6;
    s[3] = 'd';
    s[4] = 'e';
    check(s, 5, "longer, then filled");
    check(other, 3, "the other variable's");
}

function main() {
    made(12.75, 123, true, 'q');
    appended();
    resized();

    const list = ["one", "three", join("se", "ven")];
    let total = 0;
    for (const item of list) total += item.length;
    assert(total == 13, "elements");
    print("done.");
}
