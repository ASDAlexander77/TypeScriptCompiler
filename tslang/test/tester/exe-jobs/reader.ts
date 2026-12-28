import { Base } from './base';

print("reader");

export function read(e: Base, k: string): string {
    const x: any = e;
    return `${k in x} ${x[k]}`;
}
