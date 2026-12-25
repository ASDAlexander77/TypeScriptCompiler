// A character of a string given to a number is its code, assigned as well as declared with it (#2482). Assigned, it was
// made a string first: an int read the digit the text spells (`n = "42"[0]` was 4, not 52), and a u8 took a byte of the
// string's address.
class C { n: int = 0; x: number = 0; }

function f(s: string, k: int) {
    const declared: int = s[k];
    const declaredNumber: number = s[k];
    let n: int = 0;
    n = s[k];
    let x: number = 0;
    x = s[k];
    const c = new C();
    c.n = s[k];
    c.x = s[k];
    const list: int[] = [0];
    list[0] = s[k];
    let byte: u8 = 0;
    byte = s[k];
    let last: int = 0;
    for (let i = 0; i < s.length; i++) last = s[i];
    // a string stays a string
    let t: string = "";
    t = s[k];
    assert(declared == 52 && declaredNumber == 52);
    assert(n == 52 && x == 52 && c.n == 52 && c.x == 52 && list[0] == 52 && byte == 52);
    assert(last == 50);
    assert(t == "4" && t.length == 1);
}

f("42", 0);
print("done.");
