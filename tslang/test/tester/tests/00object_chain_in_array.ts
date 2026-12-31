// An array's element moved into the literal that replaces it: the insert of a hash map with chains (#2860, refused by -mm=own)
type Entry = { key: string; val: number; next: Entry | null };

class HashMap {
    private slots: (Entry | null)[] = [];
    size = 0;
    constructor(private capacity: number) { for (let i = 0; i < capacity; i++) this.slots.push(null); }
    private slot(key: string): number {
        let h = 7;
        for (let i = 0; i < key.length; i++) h = (h * 31 + key.length + i) % 1000003;
        return h % this.capacity;
    }
    set(key: string, val: number) {
        const i = this.slot(key);
        let e = this.slots[i];
        while (e) {
            if (e.key == key) { e.val = val; return; }
            e = e.next;
        }
        this.slots[i] = { key: key + "", val, next: this.slots[i] };
        this.size++;
    }
    get(key: string): number {
        let e = this.slots[this.slot(key)];
        while (e) {
            if (e.key == key) return e.val;
            e = e.next;
        }
        return -1;
    }
}

const table: (Entry | null)[] = [null, null];

function addGlobal(i: number, val: number) { table[i] = { key: "g" + val, val, next: table[i] }; }

function add(b: (Entry | null)[], i: number, val: number) { b[i] = { key: "k" + val, val, next: b[i] }; }

function text(e: Entry | null): string {
    let r = "";
    while (e) { r += e.key + " "; e = e.next; }
    return r;
}

function main() {
    for (let k = 0; k < 20; k++) {
        const m = new HashMap(4);
        for (let i = 0; i < 40; i++) m.set("k" + (i % 20), i);
        assert(m.size == 20);
        for (let i = 0; i < 20; i++) assert(m.get("k" + i) == 20 + i);
        assert(m.get("none") == -1);

        const b: (Entry | null)[] = [null, null];
        for (let i = 0; i < 5; i++) add(b, i % 2, i);
        assert(text(b[0]) == "k4 k2 k0 " && text(b[1]) == "k3 k1 ");

        // a computed index, and an array of arrays
        const g: (Entry | null)[][] = [[null], [null, null]];
        for (let i = 0; i < 5; i++) g[1][i % 2] = { key: "m" + i, val: i, next: g[1][i % 2] };
        assert(text(g[0][0]) == "" && text(g[1][0]) == "m4 m2 m0 " && text(g[1][1]) == "m3 m1 ");

        table[0] = null;
        addGlobal(0, 1); addGlobal(0, 2);
        assert(text(table[0]) == "g2 g1 ");
    }

    print("done.");
}
