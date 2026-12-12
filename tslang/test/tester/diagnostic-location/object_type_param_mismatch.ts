// A function taking one object type given where a function taking another is expected: an error, as when object types
// were tuples (since object-literal references an object type was taken for any object, and the call read the wrong one)
function g(h: { f: (o: { b: string }) => number }) { return h.f({ b: "zz" }); }
function main() { const v = { f: (o: { a: number }) => o.a }; print(g(v)); }
