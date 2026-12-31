// @check-reads false
// a read just past the end: -1 where it is checked, 0 where it is not: the place of an element popped
export function offAt(a: number[], i: number) { return a[i] ?? -1; }
export function offGeneric<T>(a: T[], i: number, d: T): T { return a[i] ?? d; }
export class Off {
    private a: number[] = [];
    constructor(n: number) { for (let i = 1; i <= n; i++) this.a.push(i); this.a.pop(); }
    at(i: number) { return this.a[i] ?? -1; }
}
export class OffOf<T> {
    private a: T[] = [];
    constructor(private d: T) { }
    add(v: T) { this.a.push(v); }
    drop() { this.a.pop(); }
    at(i: number): T { return this.a[i] ?? this.d; }
}
