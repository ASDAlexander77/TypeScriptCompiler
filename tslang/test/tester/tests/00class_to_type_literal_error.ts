// A class object given to a type literal with its method beside a field is refused with a message saying why: the
// field would be a copy while the method sees the object (#1954).
class Sq {
    side = 2;
    describe() {
        return "sq" + this.side;
    }
}

function main() {
    const d: { side: number; describe(): string } = new Sq();
    print(d.describe());
}
