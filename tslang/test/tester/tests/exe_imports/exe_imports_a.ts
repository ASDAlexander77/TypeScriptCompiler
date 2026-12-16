import { twice, Counter } from "./exe_imports_b";

// top-level code of an imported module: run before main, from the module's global constructors
export let started = twice(5);

// made when the program starts, and read by the program's own top-level code (#1543)
export const table: number[] = [];
for (let i = 0; i < 5; i++) {
    table.push(twice(i));
}

export function quadruple(n: number): number {
    return twice(twice(n));
}

export function counted(): number {
    const counter = new Counter();
    counter.add(3);
    counter.add(4);
    return counter.count;
}
