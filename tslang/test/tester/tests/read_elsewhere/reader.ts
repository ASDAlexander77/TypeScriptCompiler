import { Base } from './base';

// by a key known at run time, of the object as an `any` and as its base
export function readAny(e: Base, k: string): string {
    const x: any = e;
    return `${k in x} ${x[k]}`;
}

export function readTyped(e: Base, k: string): string {
    return `${k in e} ${e[k]}`;
}

export function write(e: Base, k: string, v: number): void {
    const x: any = e;
    x[k] = v;
}
