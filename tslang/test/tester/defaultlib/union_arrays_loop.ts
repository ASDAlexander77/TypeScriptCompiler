// for...of over a union of arrays of objects, with the library's iterator at hand (#2433)
class Box { v = 3; }

function count(all: number[][] | number[] | Box[]): number {
    let sum = 0;
    for (const item of all) {
        if (typeof item == "number") sum += item;
        else if (item instanceof Box) sum += item.v;
        else sum += item.length * 100;
    }

    return sum;
}

function main() {
    console.log(count([1, 2]));
    const rows: number[][] = [[1], [2, 3]];
    console.log(count(rows));
    const boxes: Box[] = [new Box(), new Box()];
    console.log(count(boxes));
    console.log("done.");
}

main();
