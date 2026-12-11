// Blocks of the module's code that declare one name each read their own: the discovery of the module ran them with
// no function around them, where a block's `let` is a name of the namespace, and kept the first block's. Two
// `for (let { ... } of ...)` loops of the module (which declare `.a` each) read the second loop's elements as the
// first loop's type: "Interface member 'title' can't be found in interface 'A'" (GitHub #1202).
interface A { name: string; }
interface B { title: string; }
interface C { id: number; }

let as: A[] = [{ name: "a1" }, { name: "a2" }];
let bs: B[] = [{ title: "b1" }];
let cs: C[] = [{ id: 7 }];

let text = "";

// object patterns
for (let { name } of as) { text += name; }
for (let { title } of bs) { text += title; }
for (const { id } of cs) { text += id; }

// a pattern in the loop's body, of the element
for (let x of as) { const { name } = x; text += name; }
for (let y of bs) { const { title } = y; text += title; }

// plain blocks declaring one name
{ let t = as; const { name } = t[0]; text += name; }
{ let t = bs; const { title } = t[0]; text += title; }

// array patterns
let pairs: [string, number][] = [["p", 1]];
let flags: [boolean, string][] = [[true, "q"]];
for (let [s, n] of pairs) { text += s + n; }
for (let [f, s] of flags) { text += f + s; }

print(text);
assert(text == "a1a2b17a1a2b1a1b1p1trueq", "each block reads its own");

print("done.");
