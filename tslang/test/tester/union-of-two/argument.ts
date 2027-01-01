type V = { x: number } | { y: number };
function f(v: V) { print("y" in v); }
f({ x: 1, y: 2 });
