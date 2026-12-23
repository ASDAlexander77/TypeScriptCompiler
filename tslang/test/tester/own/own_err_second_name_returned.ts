// #2414: a second name for a local that borrows, returned: what it borrows is released with the local array
class Item {
    m: number[] = [1, 2];
}

class Keeper {
    kept: number[] = [];
}

function taken() {
    const os: Item[] = [];
    os.push(new Item());
    const y = os[0].m;
    const x = y;
    print(y[0]);
    return x;
}

function main() {
    print(taken()[0]);
}

main();
