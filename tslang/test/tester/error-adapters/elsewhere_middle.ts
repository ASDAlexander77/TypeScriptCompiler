// Between elsewhere_main.ts and elsewhere_reader.ts: a class of its own that it never reads by key.
import { read, readerError } from './elsewhere_reader';

export class MiddleError extends Error {
    public code = 7;
}

export function throughMiddle(e: Error, k: string): string {
    return read(e, k);
}

export function readerErrorOfMiddle(): RangeError {
    return readerError();
}
