type V = { a: number; b: number } | { b: string; c: number };
const v: V = { a: 1, b: 2, c: 3 };
print("c" in v);
