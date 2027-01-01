// An object literal filling an interface's function-typed field with a method has no field to store to: a write through
// the interface stops the program with a message. (An arrow there is a field, and can be replaced, #2954.)
interface Holder { f: () => int; }
function set(h: Holder) { h.f = () => 2; }
function main() {
    print("printed before");
    set({ f() { return 1; } });
    print("not reached");
}
