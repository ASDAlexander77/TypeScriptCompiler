// imported by import_module_dictionary_getter.ts
export class Table<K, V> {
    keys: K[] = [];
    values: V[] = [];
}

export class Dictionary<V> {
    private index = new Table<string, int>();
    items: V[] = [];
    size() {
        return this.index.keys.length;
    }
}

export class Found {
    constructor(private n: number) {
    }

    get groups(): Dictionary<string> | undefined {
        return this.n > 0 ? new Dictionary<string>() : undefined;
    }
}
