// `.bind` of a method given straight to a method that takes a callback (#2019). Not -mm=own, where a bound method
// given to a callback is a second reference to its object (as `[1, 2].map(t)` of a bound `t` is).
class M {
    f = 2;
    times(x: number) {
        return x * this.f;
    }
}

function main() {
    const m = new M();
    assert([1, 2].map(m.times.bind(m)).join(",") == "2,4", "map of a bound method");
    print("done.");
}
