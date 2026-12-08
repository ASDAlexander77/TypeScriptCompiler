// TSLANG_ISSUES 268: an object literal pushed into an array of its shape is made as that shape, so its own methods
// read and write the shape's `number` field, not the s32 of the integer it was given
type Bumper = { x: number, bump(): void };

function main() {
    const ps: Bumper[] = [];
    for (let i = 0; i < 3; i++) ps.push({ x: i, bump() { this.x = this.x + 10; } });
    ps[1].bump();
    assert(ps[1].x == 11, "pushed literal's method");
    ps.unshift({ x: 5, bump() { this.x = this.x * 2; } });
    ps[0].bump();
    assert(ps[0].x == 10, "unshifted literal's method");
    assert(ps[2].x == 11 && ps.length == 4, "the others");
    print("done.");
}
