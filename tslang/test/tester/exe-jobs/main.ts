import { report } from './report';
import { Base } from './base';
import { Counter, total } from './totals';

print("main");

class Own extends Base {
    describe(): string {
        return "own";
    }
}

class Twice extends Counter {
    add(value: number): void {
        super.add(value * 2);
    }
}

function main() {
    report();
    const own: Base = new Own();
    print(own.describe(), total(new Twice()));
    print("done.");
}
