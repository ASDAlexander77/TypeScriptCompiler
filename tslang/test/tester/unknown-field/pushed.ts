type P = { a: number; b?: string };
const l: P[] = [];
l.push({ a: 1, z: 1 });
print(l.length);
