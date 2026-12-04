// -mm=own, TSLANG 236: a result's places are what it reads through (`this.lists[0]`); a call that overwrites
// `this.lists` still ends the borrow of it.
@final export class T {
    bag: int[] = []; lists: int[][] = [[1, 2]];
    @lends("this") get(): int[] { return this.lists[0]; }
    work() { this.lists = [[5]]; }
    run(): int { let s = 0; for (const i of this.get()) { this.work(); s += i; } return s; }
}
function main() { print(new T().run()); }
