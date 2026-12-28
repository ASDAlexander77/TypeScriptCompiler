import { numberOfAny, Total } from './export_any_number_generic';

// (each module's class is its own, of the same name)
class Amount {
    constructor(public v: number) {}
    [Symbol.toPrimitive](hint: string): number { return this.v * 100; }
    valueOf(): number { return this.v * 10; }
}

export function numberB(): number {
    const x: any = new Amount(7);
    return <number>x;
}

export function genericB(): number {
    const x: any = new Amount(7);
    return numberOfAny<any>(x);
}

export function totalB(): number {
    const total = new Total<any>();
    const x: any = new Amount(7);
    total.add(x);
    return total.sum();
}

export function makeB(): any {
    return new Amount(8);
}
