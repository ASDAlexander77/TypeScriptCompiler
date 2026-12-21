class B { x = 1; }
function main() {
    const bodies = [new B(), new B()];
    const copy = [...bodies];
    print(copy.length);
}
