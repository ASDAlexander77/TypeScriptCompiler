// The biggest file: compiled first of the modules, so fd_user.ts finds it done.

export class Shape {
    name = "shape";
}

export class Circle extends Shape {
    constructor(public r: number) {
        super();
        this.name = "circle";
    }
}

export class Slot<T> {
    constructor(public value: T) {}

    get(): T {
        return this.value;
    }
}

// nothing outside reaches it: declared only with every declaration, its field's generic instance and size with it
export class Cache {
    seen: Slot<number> = new Slot<number>(0);

    remember(v: number) {
        this.seen = new Slot<number>(v);
    }

    lookup(): number {
        return this.seen.get();
    }
}

export function area(c: Circle): number {
    return 3 * c.r * c.r;
}

export function perimeter(c: Circle): number {
    return 6 * c.r;
}

export function scaled(c: Circle, by: number): Circle {
    return new Circle(c.r * by);
}

export function sum(values: number[]): number {
    let total = 0;
    for (const v of values) {
        total += v;
    }

    return total;
}

export function largest(values: number[]): number {
    let best = values.length > 0 ? values[0] : 0;
    for (const v of values) {
        if (v > best) {
            best = v;
        }
    }

    return best;
}
