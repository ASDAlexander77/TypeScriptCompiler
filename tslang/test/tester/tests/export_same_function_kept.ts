// what import_same_function_kept.ts compares its functions with (#2723)
export class Box {
    value = 5;

    get(): number {
        return this.value;
    }
}

export function adaptedGiven(f: () => number): () => void {
    return f;
}

export class Handlers {
    list: ((x: number) => void)[] = [];

    add(f: (x: number) => void) {
        this.list.push(f);
    }

    remove(f: (x: number) => void): boolean {
        for (let i = 0; i < this.list.length; i++) {
            if (this.list[i] === f) {
                this.list.splice(i, 1);
                return true;
            }
        }

        return false;
    }
}

export const handlers = new Handlers();
