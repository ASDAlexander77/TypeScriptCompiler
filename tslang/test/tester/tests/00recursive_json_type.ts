// `Json`, the recursive type of #1616: a union that holds an array and a dictionary of itself. The dictionary is the
// default library's, which the tests compile without: as in 00object_dictionary.ts
@dictionary
class ObjectDictionary<T = any> {
    private _keys: string[] = [];
    private _values: T[] = [];

    get size() {
        return this._keys.length;
    }

    private find(key: string): int {
        for (let i = 0; i < this._keys.length; i++) {
            if (this._keys[i] == key) {
                return i;
            }
        }

        return -1;
    }

    get(key: string): T | undefined {
        const i = this.find(key);
        if (i < 0) {
            return undefined;
        }

        return this._values[i];
    }

    set(key: string, value: T | undefined) {
        if (value === undefined) {
            this.delete(key);
            return;
        }

        const i = this.find(key);
        if (i < 0) {
            this._keys.push("" + key);
            this._values.push(value);
            return;
        }

        this._values[i] = value;
    }

    [key: string]: T | undefined;

    has(key: string): boolean {
        return this.find(key) >= 0;
    }

    delete(key: string): boolean {
        const i = this.find(key);
        if (i < 0) {
            return false;
        }

        this._keys.splice(i, 1);
        this._values.splice(i, 1);
        return true;
    }

    keys(): string[] {
        const r: string[] = [];
        for (let i = 0; i < this._keys.length; i++) {
            r.push("" + this._keys[i]);
        }

        return r;
    }
}

function objectDictionaryAssign<T>(target: ObjectDictionary<T>, source: ObjectDictionary<T>) {
    for (const k in source) {
        target[k] = source[k];
    }
}

type Json = string | number | boolean | null | Json[] | { [k: string]: Json };

function text(j: Json): string {
    return "" + j;
}

// the numbers in it
function total(j: Json): number {
    if (typeof j == "number") return j;
    if (typeof j == "string" || typeof j == "boolean" || j === null) return 0;
    let r: number = 0;
    if (Array.isArray(j)) {
        for (const e of j) r += total(e);
        return r;
    }

    for (const k in j) {
        const v = j[k];
        if (v !== undefined) r += total(v);
    }

    return r;
}

function add(j: Json) {
    if (typeof j == "object" && j !== null && !Array.isArray(j)) j["added"] = [10];
}

function main() {
    const doc: Json = { name: "n", tags: ["a", 1], nested: { deep: [2, { x: null, y: 3.5 }] }, on: true };
    assert(total(doc) == 6.5);
    add(doc);
    assert(total(doc) == 16.5);
    assert(text(doc) == "[object Object]" && text([1, [2, "b"]]) == "1,2,b" && text(null) == "null" && text(true) == "true");
    for (let i = 0; i < 20; i++) assert(total([i, { v: [i] }]) == 2 * i);
    print("done.");
}

main();
