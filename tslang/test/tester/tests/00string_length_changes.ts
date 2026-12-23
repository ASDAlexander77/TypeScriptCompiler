// Ways a string's text, or the string a variable holds, changes between two reads of its length: each read finds the
// length of that time (StringLengthPass, which finds the length of a string that stays the same once).

function fill(b: i8[], t: string) {
    for (let i = 0; i < t.length; i++) { const c: int = t[i]; b[i] = c; } b[t.length] = 0;
}

function make(): i8[] {
    let b: i8[] = []; b.length = 32; return b;
}

function asText(p: Opaque): string {
    return <string>p;
}

function viaCall(): string {
    const b = make(); const p: Opaque = Ref(b[0]); fill(b, "abc"); const x = asText(p).length; fill(b, "abcdef"); return x + "/" + asText(p).length;
}

function viaRef(): string {
    const b = make(); const p: Reference<i8> = Ref(b[0]); fill(b, "abc"); const x = (<string>p).length; fill(b, "ab"); return x + "/" + (<string>p).length;
}

function oneString(): string {
    const b = make(); const p: Opaque = Ref(b[0]); fill(b, "abc"); const s = <string>p; const x = s.length; fill(b, "abcde"); return x + "/" + s.length;
}

class Holder {
    text: string = ""; add(t: string) { this.text += t; } size(): number { return this.text.length; }
}

function field(): string {
    const h = new Holder(); let r = ""; for (let i = 0; i < 4; i++) { h.add("ab"); r += h.text.length + ":" + h.size() + " "; } return r;
}

let g = "a"; function grow() { g += "bc"; }
function global(): string {
    let r = ""; for (let i = 0; i < 3; i++) { r += g.length; grow(); r += g.length + " "; } return r;
}

function captured(): string {
    let s = "a"; const f = () => { s += "xy"; }; let r = ""; for (let i = 0; i < 3; i++) { r += s.length; f(); r += s.length + " "; } return r;
}

function inArray(): string {
    const a = ["a", "bb"]; let r = ""; for (let i = 0; i < 3; i++) { r += a[0].length; a[0] += a[1]; r += a[0].length + " "; } return r;
}

function whileCond(): number {
    let s = "x"; let n: number = 0; while (s.length < 50) { const k = s.length; s = s + s; if (s.length != k * 2) n += 1000; n++; } return n * 100 + s.length;
}

function outerGrows(): string {
    let s = ""; let r = ""; for (let o = 0; o < 4; o++) { let c: number = 0; for (let i = 0; i < s.length; i++) if (s[i] == "q") c++; r += c + "," + s.length + " "; s += "qr"; if (o == 2) s = "q"; } return r;
}

function two(a: string, b: string): number {
    let n: number = 0; for (let i = 0; i < a.length && i < b.length; i++) { if (a[i] == b[i]) n++; } return n * 100 + a.length * 10 + b.length;
}

function optional(s?: string): number {
    let n: number = 0; for (let i = 0; i < 3; i++) { if (s) n += s.length; else n--; } return n;
}

function thrown(): string {
    let s = "ab"; let r = ""; for (let i = 0; i < 3; i++) { try { s += "c"; if (i == 1) throw "x"; r += s.length + " "; } catch (e) { s += "dd"; r += "!" + s.length + " "; } finally { r += s.length + ";"; } } return r;
}

function* gen() {
    let s = "a"; for (let i = 0; i < 3; i++) { yield s.length; s += "bb"; yield s.length; }
}

function generator(): string {
    let r = ""; for (const x of gen()) r += x; return r;
}

function main() {
    assert(viaCall() == "3/6", "viaCall");
    assert(viaRef() == "3/2", "viaRef");
    assert(oneString() == "3/5", "oneString");
    assert(field() == "2:2 4:4 6:6 8:8 ", "field");
    assert(global() == "13 35 57 ", "global");
    assert(captured() == "13 35 57 ", "captured");
    assert(inArray() == "13 35 57 ", "inArray");
    assert(whileCond() == 664, "whileCond");
    assert(outerGrows() == "0,0 1,2 2,4 1,1 ", "outerGrows");
    assert(two("abcd", "abxde") == 345, "two");
    assert(thrown() == "3 3;!6 6;7 7;", "thrown");
    assert(generator() == "133557", "generator");
    assert(optional("abc") == 9 && optional() == -3, "optional");
    print("done.");
}
