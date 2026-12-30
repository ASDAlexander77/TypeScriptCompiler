// what import_same_function.ts compares its functions with (#2723)
export function plusOne(x: number): number {
    return x + 1;
}

export function adapted(): (x: number, y: number) => void {
    return plusOne;
}

// adapted again: from a type that is one already
export function adaptedTwice(): (x: number, y: number, z: number) => void {
    const once: (x: number, y: number) => void = plusOne;
    return once;
}

export function same(a: (x: number) => void, b: (x: number) => void): boolean {
    return a === b;
}

export function sameAsPlusOne(f: (x: number) => void): boolean {
    return f === plusOne;
}
