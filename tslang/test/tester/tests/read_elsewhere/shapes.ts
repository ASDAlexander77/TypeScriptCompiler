import { Base, Box } from './base';

// exported, and read by no module of its own
export class Mid extends Base {
    public m = 3;
}

export class NumBox extends Box<number> {
    public unit = "cm";
}

export class Sub extends Mid {
    public b = 2;
    get twice(): number {
        return this.b * 2;
    }
}
