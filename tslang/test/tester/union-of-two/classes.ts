class A { x = 1; }
class B { y = 2; }
const v: A | B = { x: 1, y: 2 };
print("y" in v);
