// An object with methods cast to an interface that declares one of its fields as a number (`count: 0`): the literal's
// integer fields are numbers since it has methods (#1257, as TypeScript infers), so the interface reads the object as it
// is and its methods write the field the interface reads. (With `count` an s32 the cast would have cloned the object
// with the field widened, and the methods wrote the narrow value into the wide slot: it was an error.)
interface Counter {
    count: number;
    inc(): void;
}

function main() {
    const counterObj = { count: 0, inc() { this.count = this.count + 1; } };
    const c: Counter = counterObj;
    c.inc();
    assert(c.count == 1, "through the interface");
    assert(counterObj.count == 1, "the same object");
    print("done.");
}
