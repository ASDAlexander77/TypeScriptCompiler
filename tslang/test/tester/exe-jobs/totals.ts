import { Box, first } from './box';

print("totals");

export const weights = [3, 4, 5];

export class Counter {
    // (a warning: its type is any)
    public note;
    sum = 0;

    add(value: number): void {
        this.sum += value;
    }

    // no module calls it: it leaves the vtable, and the executable
    never(): string {
        return "MARKER_UNUSED";
    }
}

export function total(counter: Counter): number {
    counter.add(first<number>(weights));
    for (const weight of weights) {
        counter.add(new Box<number>(weight).value);
    }

    return counter.sum;
}
