// A generic function with a `T` of its own whose callback returns a generic class with a default (#2870)
class Box<T = u8> {
    constructor(private s: string) {}

    text(): string {
        return this.s;
    }

    bytes(): Uint8Array {
        return new Uint8Array([1, 2]);
    }
}

function serve<T = u8>(handler: (url: string) => Box): string {
    const b = handler("/x");
    return b.text() + b.bytes().length;
}

function main() {
    const r = serve((url: string): Box => new Box("hello " + url));
    assert(r == "hello /x2", r);
    console.log("done.");
}
