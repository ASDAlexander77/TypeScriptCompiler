// compiled by itself: the program linking it does not see what it reads by key (#2639)
function readKey(e: Error, key: string): string {
    const x: any = e;
    return `${key in x} ${x[key]}`;
}
