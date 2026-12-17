// a static method written before the indexer's get and set, of a generic class first used in a function (#1677)
class Vector<T> {
    private data: T[] = [];

    constructor(n: int) {
        for (let i = 0; i < n; i++) this.data.push(<T>0);
    }

    static of(...values: T[]): Vector<T> {
        const result = new Vector<T>(values.length);
        for (let i = 0; i < values.length; i++) result[i] = values[i];
        return result;
    }

    [index: int]: T;

    get(index: int): T {
        return this.data[index];
    }

    set(index: int, value: T) {
        this.data[index] = value;
    }
}

type Bytes = Vector<u8>;
type Numbers = Vector<number>;

function main() {
    const v = new Bytes(2);
    v[0] = 3;
    const w = Numbers.of(1.5, 2.5);
    assert(v[0] == 3 && v[1] == 0 && w[0] + w[1] == 4 && Bytes.of(7)[0] == 7);
    print("done.");
}

main();
