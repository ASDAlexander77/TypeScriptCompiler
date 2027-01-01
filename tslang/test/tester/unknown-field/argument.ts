function f(o: { a?: string, b?: string }) { return o.a ?? "none"; }
print(f({ a: "x", c: "typo" }));
