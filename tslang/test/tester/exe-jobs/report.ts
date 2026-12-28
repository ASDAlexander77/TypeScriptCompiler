import { label } from './labels';
import { Sub } from './shapes';
import { read } from './reader';
import { Counter, total } from './totals';

print("report", label, total(new Counter()));

export function report(): void {
    const sub = new Sub();
    print(sub.describe(), read(sub, "a"), read(sub, "b"), read(sub, "c"));
}
