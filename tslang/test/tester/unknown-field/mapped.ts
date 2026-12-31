type M<T> = { [K in keyof T]?: string };
function g(o: M<{ a: number, b: number }>) { return o.a ?? "none"; }
print(g({ a: "x", c: "typo" }));
