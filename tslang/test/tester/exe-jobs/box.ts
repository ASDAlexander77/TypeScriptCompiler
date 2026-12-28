print("box");

export class Box<T> {
    constructor(public value: T) {
    }
}

export function first<T>(items: T[]): T {
    return items[0];
}
