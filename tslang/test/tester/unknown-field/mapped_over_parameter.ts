function h<T>(v: T, o: { [K in keyof T]?: string }) { return o ? 1 : 0; }
print(h({ a: 1, b: 2 }, { a: "x", c: "typo" }));
