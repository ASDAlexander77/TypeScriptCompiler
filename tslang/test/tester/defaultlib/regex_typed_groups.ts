// what takes a string[] or a string still takes a match's groups (#2125)
const m = "2026-12-22".match(/(\d+)-(\d+)-(\d+)(T.*)?/)!;
const parts: string[] = m.slice(1, 4);
console.log(parts.length, parts.join("/"));
function total(xs: string[]): number { return xs.map(Number).reduce((a, b) => a + b, 0); }
console.log(total(m.slice(1, 4)));
const [y, mo, d] = m.slice(1, 4).map(Number);
console.log(y + mo + d);
const all: string[] = m;
console.log(all.length, all[1]);
const groups = m ? m.slice(1, 3) : [];
console.log(groups.length, groups[0]);
const some = "a1 b2".match(/\w\d/g) ?? [];
console.log(some.length, some.map(s => s.toUpperCase()).join());
const typed = m.slice(1, 4).map((s: string) => s.length);
console.log(typed.join());
function first(s: string): string { const r = s.match(/^(\w)(\d)?/); return r ? r[1] : ""; }
console.log(first("x1"), first("-") === "");
const year: string = m[1];
let text = "";
text += m[2];
text = m[3];
console.log(year, text, m[1] === "2026", m[1].padStart(6, "0"));
const byName = new Map<string, string>();
byName.set(m[1], m[2]);
console.log(byName.get("2026"));
switch (m[1]) { case "2026": console.log("this year"); break; default: console.log("other"); }
const o = { year: m[1], month: parseInt(m[2]) };
console.log(o.year.length, o.month);
console.log([...m].length, [...m][4] === undefined);
for (const g of m) { if (g) console.log(g); }
const kept = m.filter(g => g !== undefined);
console.log(kept.length);
const filtered: string[] = m.slice(1).filter(Boolean) as string[];
console.log(filtered.join("|"));
console.log("done.");
