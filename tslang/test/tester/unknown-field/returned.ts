type P = { a: number; b?: string };
function r(c: boolean): P { return c ? { a: 1 } : { a: 2, z: 1 }; }
print(r(true).a);
