// the file 00github_1144_reference_code.ts references: declarations and top-level code
let calls: number = 0;
let total: number = 0;
const made: number[] = [];

class Widget {
    n: number;
    constructor(n: number) {
        this.n = n;
    }
}

function setUp(n: number): void {
    calls += n;
    made.push(new Widget(n).n);
}

setUp(2);
for (let i = 0; i < 5; i++) {
    total += 2;
}
