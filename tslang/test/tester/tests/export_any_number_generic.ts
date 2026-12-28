export function numberOfAny<T>(x: T): number {
    const boxed: any = x;
    return <number>boxed;
}

export class Total<T> {
    items: T[] = [];

    add(x: T): void {
        this.items.push(x);
    }

    sum(): number {
        let s = 0;
        for (const item of this.items) {
            const boxed: any = item;
            s += <number>boxed;
        }

        return s;
    }
}
