// generic classes first made inside a function (#3078, #3079)
interface Query<T> { where(k: T): Query<T>; count(): number; }
class List<T> implements Query<T> {
    n = 0;
    where(k: T): Query<T> { this.n++; return this; }
    count() { return this.n; }
}
class Registry<T> {
    static all: Registry<any>[] = [];
    static made = 0;
    items: T[] = [];
    constructor() { Registry.made++; }
    add(v: T) { this.items.push(v); return this; }
}
function main() {
    const q: Query<number> = new List<number>();
    console.log(q.where(1).where(2).count());
    const r = new Registry<number>().add(1.5), t = new Registry<string>().add("x");
    console.log(r.items.length, t.items[0], Registry.made, Registry.all.length);
}
main();
console.log("done.");
