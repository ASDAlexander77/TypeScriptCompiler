// a Map is not converted entry by entry, as a Record is: it stays the same Map in JavaScript (#2382)
const m = new Map<string, number | undefined>([["a", 1], ["b", 2]]);
const p = m as Map<string, number>;
console.log(p.get("a"), p.get("b"));
