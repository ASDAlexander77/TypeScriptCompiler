type P = { a: number; b?: string };
function d(o: P = { a: 1, z: 1 }) { return o.a; }
print(d());
