// a class object is no tuple: its fields have no place in one (it crashed the compiler)
class D { constructor(public n: number) {} }
const t = new D(1) as [number, string];
print(t[0]);
