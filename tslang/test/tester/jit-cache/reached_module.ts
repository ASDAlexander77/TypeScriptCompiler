// A module the JIT cache declares from its object's declarations (jit-cache-reached.cmake): functions and globals the
// program names, through a named, a default and a namespace import, and some it never names.
export function used(x: number) {
    return x + 1;
}

export function unused1(x: number) {
    return x * 2;
}

export function unused2() {
    return "no";
}

export let usedCount = 3;
export let unusedCount = 4;
// of a type on the heap: a global of a memory model's own
export let usedNames = ["a", "b"];
export let unusedNames = ["c"];

export interface Shape {
    area(): number;
}

// the program names Shape only through this function's declaration
export function makeSquare(side: number): Shape {
    return { area: () => side * side };
}

export function viaNamespace() {
    return 7;
}

// `__` is escaped by the parser (`___dunder`): its name read as the program's are
export function __dunder() {
    return 5;
}

export default function defaultFn() {
    return 11;
}
