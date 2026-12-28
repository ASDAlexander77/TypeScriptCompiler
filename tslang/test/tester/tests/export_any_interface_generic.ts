export interface Named {
    name(): string;
}

export function nameOf<T>(x: T): string {
    const boxed: any = x;
    return "" + (<Named>boxed).name();
}
