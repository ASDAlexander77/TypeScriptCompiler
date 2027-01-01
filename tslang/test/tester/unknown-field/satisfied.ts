type P = { a: number; b?: string };
const t = { a: 1, z: 1 } satisfies P;
print(t.a);
