// the same names in a namespace of the program's: its own classes, beside the library's (#1417)
namespace Mine {
    export class Map<K, V> {
        constructor(public x: int, public y: int, public z: int) {}
    }
    export class ErrorEvent {
        constructor(public b: int, public c: int) {}
    }
}

function main() {
    const m = new Map<string, int>();
    m.set("a", 7);
    print(new Mine.Map<int, int>(1, 2, 3).z, new Mine.ErrorEvent(1, 2).c, m.get("a"));
    print("ALL DONE");
}
