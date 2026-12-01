// -mm=own: `S` is exported, so another module may extend it and override `area` with one that overwrites `color`.
// The virtual call has candidates this module cannot see, so `color` read before it may be freed by it: it was an
// error, "a value that borrows 'this.color' is used here after it may be released or overwritten". The string is
// copied now, as a `let` holding it is (USER RULING 11-27).
export class S {
    color: string = "red";
    w: number = 2;
    area() {
        return this.w * 2;
    }

    describe() {
        return `${this.color} area=${this.area()}`;
    }
}

function main() {
    print(new S().describe());
}
