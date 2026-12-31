type P = { a: number; b?: string };
let s: P = { a: 1 };
s = { a: 2, z() { return 1; } };
print(s.a);
