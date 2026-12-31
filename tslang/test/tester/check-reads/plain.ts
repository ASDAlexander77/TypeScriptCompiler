// a read just past the end: -1 where it is checked, 0 where it is not: the place of an element popped
export function plainAt(a: number[], i: number) { return a[i] ?? -1; }
export function plainGeneric<T>(a: T[], i: number, d: T): T { return a[i] ?? d; }
export class Plain {
    private a: number[] = [];
    constructor(n: number) { for (let i = 1; i <= n; i++) this.a.push(i); this.a.pop(); }
    at(i: number) { return this.a[i] ?? -1; }
}
export class PlainOf<T> {
    private a: T[] = [];
    constructor(private d: T) { }
    add(v: T) { this.a.push(v); }
    drop() { this.a.pop(); }
    at(i: number): T { return this.a[i] ?? this.d; }
}
