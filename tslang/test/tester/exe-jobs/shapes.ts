import { Base } from './base';

print("shapes");

// read by key in reader.ts, which knows Base only: this module is generated again, with the keys of Sub
export class Sub extends Base {
    public b = 2;

    describe(): string {
        return "sub";
    }
}
