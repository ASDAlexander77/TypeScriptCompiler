type P = { a: number; b?: string };
function m<T>(v: T, o: P) { return o.a; }
print(m(1, { a: 1, z: 1 }));
