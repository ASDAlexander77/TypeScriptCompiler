// A text built in a loop, then appended to with what a call gives (#2738): the builder gave its buffer up, which moves a
// text of more than 4 KB, between the read and the append.
class Out { t = ""; n = 0; part(): string { this.n++; return "<" + `${this.n}` + ">"; }
  go(k: number) { for (let i = 0; i < k; i++) this.t += "0123456789"; this.t += this.part(); return this.t.length; } }
let log = ""; function part(): string { return log.length > 5 ? "!" : "?"; }
function go(k: number) { for (let i = 0; i < k; i++) log += "0123456789"; log += part(); }
function sum(t: string): number { let c = 0; for (let i = 0; i < t.length; i++) if (t[i] == "5") c++; return c; }
function main() {
  const o = new Out(); let junk: string[] = [];
  for (let r = 0; r < 60; r++) { o.go(10 + r * 37); go(10 + r * 41); junk.push(o.t + "x"); if (junk.length > 9) junk = []; }
  assert(o.t.length == 661131 && sum(o.t) == 66106, "the field");
  assert(log.length == 731760 && sum(log) == 73170, "the variable");
  print("done.");
}
