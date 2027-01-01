type V = { x: number } | { y: number };
const o = { x: 1, y: 2, z: 3 };
const v: V = o;
print("y" in v);
