// #2414: a second name for a local that borrows, stored: the array would have two owners
class Item {
    m: number[] = [1, 2];
}

class Keeper {
    kept: number[] = [];
}

function main() {
    const os: Item[] = [];
    os.push(new Item());
    const k = new Keeper();
    const y = os[0].m;
    const x = y;
    print(x[0]);
    k.kept = x;
    print(os[0].m.length);
}

main();
