// -mm=own, TSLANG 245: a merge of two borrowing calls' results is a borrow of each; a call that overwrites what they
// read still ends it.
class Span { a = 1.0; }
@final class Terrain {
    private t: Span = new Span(); private r: Span = new Span();
    tunnelSpan(i: int): Span { return this.t; } bridgeSpan(i: int): Span { return this.r; }
    reset(): void { this.t = new Span(); this.r = new Span(); }
}
function afterReset(terrain: Terrain, tunnel: boolean): number {
    const f = tunnel ? terrain.tunnelSpan(0) : terrain.bridgeSpan(0);
    terrain.reset(); return f.a;
}
function main() { print(afterReset(new Terrain(), false)); }
