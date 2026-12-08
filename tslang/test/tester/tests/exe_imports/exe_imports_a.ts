import { twice, Counter } from "./exe_imports_b";

// top-level code of an imported module: run before main, from the module's global constructors
export let started = twice(5);

export function quadruple(n: number): number {
    return twice(twice(n));
}

export function counted(): number {
    const counter = new Counter();
    counter.add(3);
    counter.add(4);
    return counter.count;
}
