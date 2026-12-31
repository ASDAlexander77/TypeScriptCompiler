type U = { kind: "x"; x: number } | { kind: "y"; y: number };
const u: U = { kind: "x", x: 1, y: 1 };
print(u.kind);
