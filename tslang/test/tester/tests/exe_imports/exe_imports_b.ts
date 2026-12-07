export function twice(n: number): number {
    return n * 2;
}

export class Counter {
    count = 0;
    add(n: number) {
        this.count += n;
    }
}
