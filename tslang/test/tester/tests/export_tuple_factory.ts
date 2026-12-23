// Tuples made by another module, for import_tuple_factory.ts (#2410)
export type Desc = [size: number, flag: boolean];

export function make(size: number): Desc {
    return [size, false];
}

export class Factory {
    constructor(private size: number) {}
    make(): Desc {
        return [this.size, false];
    }
}

export const makeDouble = (size: number): Desc => [size * 2, false];
