// `safe = SAFE` with `const SAFE = 2` is an s32 field (integer literals are), so `this.safe -= dt` drops the
// fraction: warned, naming the field (GitHub #1144 item 1).
const SAFE = 2;
class S {
    safe = SAFE;
    tick(dt: number): void {
        this.safe -= dt;
    }
}
const s = new S();
s.tick(0.25);
print(s.safe);
