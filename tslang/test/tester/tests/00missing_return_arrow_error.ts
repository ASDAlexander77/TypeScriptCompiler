// An arrow that can end without a `return` (#2700)
const f = (x: number): number => { if (x > 0) return 7; };
print(f(1));
