// TSLANG 240: once refused; the value given to the call that may free it now takes a reference of its own across
// the call (USER RULING 11-27, TSLANG 219), and the output matches -mm=rc.
// -mm=own used to reject: `strlen` is declared without `@nodrops`, so the method that calls it may destroy anything,
// and `this.value` (public: not one TSLANG 73 keeps) cannot be lent to it (own_declared_no_drops).
declare function strlen(s: string): index;

namespace __S {
    export function size(this: string): int {
        return <int>strlen(this);
    }
}

class W {
    constructor(public value: string) {}

    size(): int {
        return this.value.size();
    }
}

function main() {
    const w = new W("abc");
    print(w.size());
}
