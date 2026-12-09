// A base class's field typed by an integer literal, written with a fraction in a subclass: warned.
class A {
    n = 0;
}
class B extends A {
    step(d: number): void {
        this.n += d;
    }
}
const b = new B();
b.step(0.5);
print(b.n);
