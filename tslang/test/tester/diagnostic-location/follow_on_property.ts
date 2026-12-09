// A member that is not there is one error at its place: its callers' "Class member 'nope' can't be found" and
// "Can't resolve property 'nope' of type C" at the same place followed it.
class C { x = 1; }
function main() {
    const c = new C();
    const y = c.nope;
    print(y);
}
