interface I { a: number }
interface J extends I { j?: number }
const j: J = { a: 1, j: 2, z: 1 };
print(j.a);
