// Functions that can end without a `return`, whose type does not include undefined (#2700): one error each, five
function first(a: number): number { if (a > 0) return 1; }
function second(x: number): string { switch (x) { case 1: return "one"; } }
class Q { fourth(x: number): string { while (x > 0) { return "m"; } } }
function fifth(): number { }
function sixth(x: number): boolean { a: while (true) { if (x > 0) break a; return true; } }
first(1); second(1); new Q().fourth(1); fifth(); sixth(1);
