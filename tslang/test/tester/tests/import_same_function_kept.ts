// function values kept by another file of the program or by a shared library, and compared there (#2723)
import { Box, adaptedGiven, Handlers, handlers } from './export_same_function_kept'

let calls = 0;

function onNumber(x: number): number {
    calls += x;
    return calls;
}

function onOther(x: number): number {
    return x;
}

function one(): number {
    return 1;
}

function main() {
    handlers.add(onNumber);
    handlers.add(onOther);
    for (const each of handlers.list) {
        each(3);
    }

    assert(calls == 3, "called");
    const adapted: (x: number) => void = onNumber;
    assert(handlers.remove(adapted), "removed by another adapter");
    assert(!handlers.remove(onNumber), "removed once");
    assert(handlers.list.length == 1, "one is left");
    assert(handlers.remove(onOther), "removed");

    const own = new Handlers();
    const captured = 7;
    const closure = (x: number) => x + captured;
    own.add(closure);
    assert(!own.remove((x: number) => x + captured), "another closure");
    assert(own.remove(closure), "a closure");

    // a function value given there: the adapter holds it
    const oneHere: () => void = one;
    assert(adaptedGiven(one) === oneHere, "held there, adapted here");
    assert(adaptedGiven(one) === adaptedGiven(one), "held there twice");

    const box = new Box();
    const get = () => box.value;
    const getHere: () => void = get;
    assert(adaptedGiven(get) === getHere, "a closure held there");
    assert(adaptedGiven(() => 1) !== getHere, "another held there");
    print("done.");
}
