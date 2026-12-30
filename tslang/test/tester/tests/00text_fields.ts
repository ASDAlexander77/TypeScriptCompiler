// texts appended to where a field, a static field, an exported variable or a `try` is (#2732): the same as made anew each time
const expected = [
    "two a 600 915445",
    "two b 300 740715",
    "t0 600 915445",
    "t1 601 378774",
    "a 602 742025",
    "many 9846",
    "mixed 992 155762",
    "other 150 327946",
    "kept 50 785256",
    "b 1592 379748",
    "a 2584 7768",
    "sub 100 131922",
    "more 100 131922",
    "looked 10 291698",
    "static 100 392831",
    "seen 51 846196",
    "shared 464 552926",
    "own 264 898186",
    "both 22 720496",
    "nested 2604 248364",
    "nested 20 597873",
];
let line = 0;
function note(s: string) { if (line >= expected.length || s != expected[line]) print("got", s, "wanted", line < expected.length ? expected[line] : "nothing"); assert(line < expected.length && s == expected[line], "as Node"); line++; }
class Log {
    text = "";
    other = "";
    static all = "";
    static seen = "";
    add(x: string) { this.text += x; }
    both(x: string) { this.text += x; this.other += this.text.length; }
    get(): string { return this.text; }
    addCall(i: number) { this.text += this.part(i); }
    part(i: number): string { return `<${i}>`; }
    addReading(i: number) { this.text += this.reads(i); }
    reads(i: number): string { kept.push(this.text); return "r"; }
    addWriting() { this.text += this.writes(); }
    writes(): string { this.text += "w"; return "W"; }
    addTry(i: number) { try { this.text += this.mayThrow(i); } catch (e) { this.text += "!"; } }
    mayThrow(i: number): string { if (i % 5 == 3) throw i; return "t"; }
    twice() { this.text += this.text; }
    take(o: Log) { this.text += o.text; o.text += this.text; }
    addThrows() { this.text += this.throws(); }
    throws(): string { throw 1; }
    addNested() { this.text += readsAndThrows(this); }
    static put(x: string) { Log.all += x; }
}
class Sub extends Log { more = ""; add(x: string) { super.add(x); this.more += x; } look(): string { return this.text; } }
export let shared = "";
let own = "";
let kept: string[] = [];

function share(x: string) { shared += x; }
function part(i: number): string { if (i % 7 == 2) throw i; return "p" + i; }
function tryShared(i: number) { try { shared += part(i); } catch (e) { shared += "e"; } finally { shared += "f"; } }
function tryOwn(i: number) { try { own += part(i); } catch (e) { own += "e"; } }
function readsAndThrows(l: Log): string { kept.push(l.text); try { l.addThrows(); } catch (e) { } return "z"; }
const letters = "abcdefghijklmnopqrstuvwxyzW<>0123456789!";
function at(c: string): number { for (let i = 0; i < letters.length; i++) if (letters[i] == c) return i; return 99; }
function sum(t: string): number { let h = 7; for (let i = 0; i < t.length; i++) h = (h * 31 + letters.length + at(t[i])) % 1000003; return h; }
function show(tag: string, t: string) { note(`${tag} ${t.length} ${sum(t)}`); }
function showKept(tag: string) { let h = 0; for (const t of kept) h = (h * 7 + sum(t)) % 1000003; note(`${tag} ${kept.length} ${h}`); kept = []; }

function main() {
    const a = new Log(); const b = new Log(); const logs: Log[] = [];
    for (let i = 0; i < 40; i++) logs.push(new Log());
    for (let i = 0; i < 300; i++) { a.add("ab"); b.add("c"); }
    show("two a", a.text); show("two b", b.text);
    const t0 = a.text; a.add("x"); const t1 = a.get(); a.add("y"); show("t0", t0); show("t1", t1); show("a", a.text);
    for (let i = 0; i < 1200; i++) logs[i % 40].add(`${i}`);
    let h = 0; for (const l of logs) h = (h * 3 + sum(l.text)) % 1000003; note(`many ${h}`);
    for (let i = 0; i < 50; i++) { a.both("q"); a.addCall(i); a.addReading(i); a.addWriting(); a.addTry(i); }
    show("mixed", a.text); show("other", a.other); showKept("kept");
    b.twice(); b.take(a); show("b", b.text); show("a", a.text);
    const s = new Sub(); for (let i = 0; i < 100; i++) { s.add("s"); if (i % 10 == 0) kept.push(s.look()); } show("sub", s.text); show("more", s.more); showKept("looked");
    for (let i = 0; i < 100; i++) { Log.put("z"); if (i == 50) Log.seen = Log.all; } show("static", Log.all); show("seen", Log.seen);
    for (let i = 0; i < 100; i++) { share("s"); if (i % 9 == 0) kept.push(shared); tryShared(i); tryOwn(i); if (i % 11 == 0) kept.push(own); }
    show("shared", shared); show("own", own); showKept("both");
    for (let i = 0; i < 20; i++) a.addNested(); show("nested", a.text); showKept("nested");
    assert(line == expected.length, "every line");
    print("done.");
}
