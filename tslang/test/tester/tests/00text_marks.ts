// A text appended to a module's variable by functions called in a loop grows where it is (#2722); every way something else
// may see the text while it does. The lines are Node's.
let line = 0;
const expected: string[] = [
    "804678 600",
    "804678 944953 293463 97333 600 601 602",
    "260043",
    "114569",
    "calls 1003 1 0 0 -1",
    "667911",
    "keeps 1113 1 40 42115 1110",
    "104323",
    "730621",
    "171 882550",
    "27803 124899",
    "389060 976601",
    "59681 4524",
    "litz",
    "yy",
    "many 192 3392 54 43395 182",
    "542977",
    "g0|g0g1|g0g1g2| g0g1g2end",
    "101 102 88162 733023",
    "292 293 819923 417545",
];
function say(t: string) { assert(line < expected.length && t == expected[line], t); line++; }
// module variables appended to from functions: every way a text can be seen by something else (#2722)
let log = "";
let other = "x";
let deep = "";
let made = "";
let seen: string[] = [];
class S { static text = "s"; static add(x: string) { S.text += x; } }
function add(x: string) { log += x; }
function add2(x: string) { log += x + "," + x.length; }
function name(i: number) { return "n" + i; }
function call(i: number) { log += name(i); }
function self(i: number): string { log += "<" + i + ">"; return "r" + i; }
function calls(i: number) { log += self(i); }
function keeps(i: number): string { const was = log; seen.push(was); return "k" + i; }
function callKeeps(i: number) { log += keeps(i); }
function get() { return log; }
function throwing(i: number): string { if (i % 2 == 1) throw "odd"; return "t" + i; }
function addThrowing(i: number) { log += throwing(i); }
function rec(n: number) { if (n > 0) { deep += n; rec(n - 1); deep += "-"; } }
function twice(x: string) { log += x; other = log; log += x; }
function cross() { log += other; other += log; }
function selfTwice() { log += log; }
function replace(x: string) { log = x; }
function many(k: number) { for (let i = 0; i < k; i++) { log += i; if (i % 7 == 3) seen.push(log); } }
function* gen() { for (let i = 0; i < 3; i++) { made += "g" + i; yield made; } }
function check(tag: string) { let s = 0; for (const c of seen) { s += c.length; } say(`${tag}` + " " + `${log.length}` + " " + `${other.length}` + " " + `${seen.length}` + " " + `${s}` + " " + `${seen.length > 0 ? seen[seen.length - 1].length : -1}`); }
function sum(t: string): number { let h = 0; for (const c of t) h = (h * 31 + (c == "a" ? 1 : c == "b" ? 2 : c == "<" ? 3 : c == "k" ? 4 : c == "1" ? 5 : c == "n" ? 6 : 7)) % 1000003; return h; }
// a call that keeps the text, then starts an append that throws: the text was seen
let story = "";
let seenStory = "";
function tell(x: string) { story += x; }
function fails(): string { throw 1; }
function tellFailing() { story += fails(); }
function readsThenFails(): string { seenStory = story; try { tellFailing(); } catch (e) { } return "z"; }
function tellReading() { story += readsThenFails(); }
function throwsInCall() {
    for (let i = 0; i < 40; i++) tell("ab");
    tellReading();
    assert(seenStory.length == 80, "the text read is left alone");
    assert(story.length == 81, "and appended to");
}
function main() {
    throwsInCall();
    for (let i = 0; i < 300; i++) add("ab");
    say(`${sum(log)}` + " " + `${log.length}`);
    const a = log; add("c"); const b = get(); add("d"); const c = get(); add("e");
    say(`${sum(a)}` + " " + `${sum(b)}` + " " + `${sum(c)}` + " " + `${sum(log)}` + " " + `${a.length}` + " " + `${b.length}` + " " + `${c.length}`);
    for (let i = 0; i < 50; i++) { add2("q"); call(i); }
    say(`${sum(log)}`);
    for (let i = 0; i < 40; i++) calls(i);
    say(`${sum(log)}`); check("calls");
    for (let i = 0; i < 40; i++) callKeeps(i);
    say(`${sum(log)}`); check("keeps"); let h = 0; for (const t of seen) h = (h * 7 + sum(t)) % 1000003; say(`${h}`);
    for (let i = 0; i < 10; i++) { try { addThrowing(i); } catch (e) { add("!"); } }
    say(`${sum(log)}`);
    rec(60); say(`${deep.length}` + " " + `${sum(deep)}`);
    twice("tw"); say(`${sum(log)}` + " " + `${sum(other)}`); cross(); say(`${sum(log)}` + " " + `${sum(other)}`); selfTwice(); say(`${sum(log)}` + " " + `${log.length}`);
    replace("lit"); add("z"); say(`${log}`); replace(""); add("y"); add("y"); say(`${log}`);
    many(100); check("many"); h = 0; for (const t of seen) h = (h * 7 + sum(t)) % 1000003; say(`${h}`);
    let parts = ""; for (const g of gen()) parts += g + "|"; made += "end"; say(`${parts}` + " " + `${made}`);
    for (let i = 0; i < 100; i++) S.add("p"); const st = S.text; S.add("q"); say(`${st.length}` + " " + `${S.text.length}` + " " + `${sum(st)}` + " " + `${sum(S.text)}`);
    const f = (x: string) => { log += x; }; for (let i = 0; i < 100; i++) f("f"); const kept = log; f("g"); say(`${kept.length}` + " " + `${log.length}` + " " + `${sum(kept)}` + " " + `${sum(log)}`);
    assert(line == expected.length, "all lines");
    print("done.");
}
