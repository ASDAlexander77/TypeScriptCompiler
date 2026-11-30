// a method body that makes the deeper instantiation makes the next one too, in each one's body, without end:
// every body of every instantiation is generated, so this stays TS2589 (a field or a signature alone is not)
class Wrap<T> {
    constructor(public d: T[]) {}
    nest(): Wrap<T[]> { return new Wrap<T[]>([this.d]); }
}

function main() {
    const w = new Wrap<number>([1, 2]);
    print(w.d.length);
}
