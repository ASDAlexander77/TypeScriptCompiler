// A generic method of a generic interface whose result names the interface again with the method's own type parameter
// (`groupBy<K>(...): Query<Grouping<K, T>>`): its instantiation is deferred as any other nested one is. It was made in
// full, and its groupBy made the next one, until the limits: 70 s and 2 GB to report TS2589 for a program TypeScript
// accepts (#1462, tsc's infinitelyExpandingTypes4.ts)

interface Query<T> {
    count(): number;
    groupBy<K>(keySelector: (item: T) => K): Query<Grouping<K, T>>;
}

interface QueryEnumerator<T> {
    count(): number;
    groupBy<K>(keySelector: (item: T) => K): QueryEnumerator<Grouping<K, T>>;
}

interface Grouping<K, T> extends Query<T> {
    key(): K;
}

let q1: Query<number>;
let q2: QueryEnumerator<number>;
let q3: Query<number>;

function main() {
    print("done.");
}
