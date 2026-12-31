class A { constructor(public v = 1) {} }
const a = new A();
a.v = 0.5;
print(a.v);
