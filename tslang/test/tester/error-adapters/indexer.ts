// A class with an indexer: its bounds check throws a RangeError.
class Numbers {
    private items: number[] = [];

    public add(value: number): void {
        this.items.push(value);
    }

    [index: number]: number;

    get(index: number): number {
        return this.items[index];
    }

    set(index: number, value: number) {
        this.items[index] = value;
    }
}

const numbers = new Numbers();
numbers.add(1);
numbers.add(2);
numbers[1] = 5;
console.log(numbers[0], numbers[1]);
try {
    numbers[-1] = 1;
    console.log("not thrown");
} catch (e) {
    console.log("caught");
}

console.log("ALL DONE");
