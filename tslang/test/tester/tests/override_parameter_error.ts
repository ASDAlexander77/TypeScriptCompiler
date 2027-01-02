class A { m(p: [number, number]): number { return p[0]; } }
class B extends A { m(p: number[]): number { return p.length; } }
const a: A = new B();
print(a.m([1, 2]));
