type P = { a: number; b?: string };
class K { constructor(public p: P) { } }
print(new K({ a: 1, z: 1 }).p.a);
