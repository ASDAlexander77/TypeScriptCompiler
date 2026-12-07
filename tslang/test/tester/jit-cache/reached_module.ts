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

export default function defaultFn() {
    return 11;
}
