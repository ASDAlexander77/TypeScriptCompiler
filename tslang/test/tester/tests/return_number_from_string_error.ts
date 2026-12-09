// A number returned from a method that returns a string is an error (TS2322).
class C {
    name(): string {
        return 5;
    }
}

function main() {
    new C().name();
}
