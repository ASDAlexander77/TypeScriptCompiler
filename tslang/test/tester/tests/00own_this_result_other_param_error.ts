// a ': this' method returning another parameter, not the object it is called on: refused (callers would take it for
// that object)
class B {
    n = 0;
    other(b: B): this {
        return <this>b;
    }
}

function main() {
    const a = new B();
    print(a.other(new B()).n);
}
