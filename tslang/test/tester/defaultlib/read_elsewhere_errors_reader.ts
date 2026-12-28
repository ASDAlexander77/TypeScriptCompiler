export function readKey(e: Error, k: string): string {
    const x: any = e;
    return `${k in x} ${x[k]}`;
}
