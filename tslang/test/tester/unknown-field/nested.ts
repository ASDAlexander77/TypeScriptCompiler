type P = { a: number; b?: string };
const n: { p: P; q?: P[] } = { p: { a: 1 }, q: [{ a: 1 }, { a: 2, z: 1 }] };
print(n.p.a);
