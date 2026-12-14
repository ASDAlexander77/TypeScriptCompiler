// a module's exported class named as one of the default library's (#1417)
export class Map<K, V> {
    constructor(public x: int, public y: int, public z: int) {}
}

function main() {
    print(new Map<int, int>(1, 2, 3).z);
}
