// A text made longer by the callback of a reduce, one of many in the program: in place, unless something else keeps the
// text it was given (#2689). Copied at each step, 40000 pieces took 2 seconds
const words: string[] = [];
for (let i = 0; i < 5000; i++) words.push("abcd" + i % 10);
const few = ["a", "bb", "", "c", "dd", "e", "ff", "g", "hh", "i"];

function join(a: string[], f: (s: string, x: string) => string, start: string) { return a.reduce(f, start); }

const kept: string[] = [];
let last = "";
let turn = 0;
const fs = [
    (s: string, x: string) => s + x,
    (s: string, x: string) => s + "," + x,
    (s: string, x: string) => s + x + ";",
    (s: string, x: string) => `${s}${x}`,
    (s: string, x: string) => `<${s}${x}>`,
    (s: string, x: string) => x + s,
    (s: string, x: string) => { kept.push(s); return s + x; },
    (s: string, x: string) => { const r = s + x; kept.push(r); return r; },
    (s: string, x: string) => { last = s; return s + x + s.length; },
    (s: string, x: string) => { turn++; return turn % 3 == 0 ? s : s + x; },
    (s: string, x: string) => x.length > 1 ? s : x,
    (s: string, x: string) => s + s,
];

console.log(words.reduce((s, x) => s + x, "").length);
console.log(words.reduce((s, x) => s + "," + x, "").length);
console.log(words.reduce((s, x) => s + x + ";", "").length);
console.log(words.reduce((s, x) => `${s}${x}`, "").length);
for (const f of fs) console.log(join(few, f, "-"));
console.log(kept.join("|"));
console.log(last);

// the start is nobody else's to change, nor what a turn left behind
const start = "start";
for (const f of fs.slice(0, 8)) join(few, f, start);
console.log(start, few.join(), kept.length);
for (let i = 0; i < 3; i++) console.log(few.reduce((s, x) => { const t = s + i; return t + x; }, start));
console.log(few.reduceRight((s, x) => s + x, start));
console.log("done.");
