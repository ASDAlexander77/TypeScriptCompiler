// A module the JIT cache declares from its object's declarations (jit-cache-predeclare.cmake): a class with a field of
// a generic class's specialization, an interface, an exported global, an enum and a generic function.
export class Box<T> {
    constructor(public value: T) {}

    get(): T {
        return this.value;
    }
}

export class Counter {
    box = new Box<number>(0);
    total = 0;

    add(step: number) {
        this.box.value += step;
        this.total++;
    }

    get(): number {
        return this.box.get();
    }
}

export interface Named {
    name: string;
}

export let created = 0;

export function makeCounter(): Counter {
    created++;
    return new Counter();
}

export function describe(named: Named) {
    return "name " + named.name;
}

export enum Color {
    Red,
    Green
}

export function first<T>(value: T) {
    return [value][0];
}
