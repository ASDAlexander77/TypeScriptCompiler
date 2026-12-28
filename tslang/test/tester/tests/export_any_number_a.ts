import { numberOfAny, Total } from './export_any_number_generic';

// (each module's class is its own, of the same name)
class Amount {
    constructor(public v: number) {}
    valueOf(): number { return this.v; }
}

export function numberA(): number {
    const x: any = new Amount(7);
    return <number>x;
}

export function genericA(): number {
    const x: any = new Amount(7);
    return numberOfAny<any>(x);
}

export function totalA(): number {
    const total = new Total<any>();
    const x: any = new Amount(7);
    total.add(x);
    return total.sum();
}

export function makeA(): any {
    return new Amount(8);
}
