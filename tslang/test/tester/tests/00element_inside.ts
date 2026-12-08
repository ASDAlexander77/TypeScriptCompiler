// __loadInside / __storeInside: an element the caller has proved inside the array, read or written with no
// growth and no empty-array select (GitHub #1144 item 5), as the default library's TypedArray get/set use
// them behind their window checks. element-inside-ir.cmake checks `step`'s optimized IR.
class Win {
    data: f32[];
    first: int;
    count: int;
    constructor(n: int, first: int) {
        const d: f32[] = [];
        d.length = n;
        this.data = d;
        this.first = first;
        this.count = n - first;
    }

    get(i: int): f32 {
        if (i < 0 || i >= this.count) return 0;
        return __loadInside(this.data, this.first + i);
    }

    set(i: int, v: f32) {
        if (i < 0 || i >= this.count) return;
        __storeInside(this.data, this.first + i, v);
    }
}

export function step(w: Win, n: int) {
    for (let i = 0; i < n; i++) w.set(i, w.get(i) * 0.5 + 1);
}

function main() {
    const w = new Win(8, 2);
    step(w, 6);
    assert(w.get(0) == 1 && w.data[2] == 1 && w.data[1] == 0, "inside the window, at first + i");

    w.set(6, 9);
    assert(w.data.length == 8 && w.get(6) == 0, "past the window: dropped, read 0");

    const b: boolean[] = [false];
    __storeInside(b, 0, true);
    assert(__loadInside(b, 0), "boolean");

    const i8: s8[] = [0];
    __storeInside(i8, 0, -3);
    assert(__loadInside(i8, 0) == -3, "s8");

    // a Shared payload, as TypedArray's store is
    const d2: f32[] = [];
    d2.length = 2;
    const shared = new Shared<f32[]>(d2);
    __storeInside(shared.value, 1, 4);
    assert(__loadInside(shared.value, 1) == 4 && __loadInside(shared.value, 0) == 0, "through a Shared payload");

    print("done.");
}
