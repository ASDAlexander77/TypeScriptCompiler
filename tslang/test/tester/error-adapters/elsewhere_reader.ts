// The deepest of three modules (elsewhere_main.ts): it reads errors by key through any, knows the classes of none but its own,
// and has a class of its own that only the others read so.
export function read(e: Error, k: string): string {
    const x: any = e;
    return `${k in x} ${x[k]}`;
}

export function keysOf(e: Error): string {
    const x: any = e;
    let keys = "";
    for (const k in x) {
        keys += " " + k;
    }

    return keys;
}

// the library's adapter refuses what the class has not got, and the class's own takes what it has
export function write(e: Error, k: string, value: number): string {
    const x: any = e;
    try {
        x[k] = value;
        return `written ${x[k]}`;
    } catch (refused: any) {
        return refused["name"];
    }
}

export class ReaderError extends RangeError {
    public depth = 2;
}

export function readerError(): RangeError {
    return new ReaderError("of the reader");
}
