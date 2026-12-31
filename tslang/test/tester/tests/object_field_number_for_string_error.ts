// A number given for a string where a field or an element of a literal is, or a field of an object made before: refused, as an
// assignment is. Each was converted as `<string>5` is (#2833)
interface Named { name: string; }
type Row = { name: string; on: boolean };
function take(n: Named): void { print(n.name); }
function takeAny<T>(v: T, n: Named): void { print(n.name); }

function argument() { take({ name: 5 }); }
function variable() { const n: Named = { name: 6 }; print(n.name); }
function element() { const list: Named[] = [{ name: 7 }]; print(list.length); }
function generic() { takeAny(1, { name: 8 }); }
function tuple() { const pair: [string, number] = [9, 1]; print(pair[0]); }
function array() { const texts: string[] = ["a", 10]; print(texts[1]); }
function flag() { const row: Row = { name: "a", on: "yes" }; print(row.on); }
function returned(): Named { return { name: 11 }; }
function made() { const m = { name: 12 }; take(m); }
