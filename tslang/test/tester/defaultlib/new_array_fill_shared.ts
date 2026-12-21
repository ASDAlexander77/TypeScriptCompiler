// new Array(n).fill(v) of an object (#2057): one object in every slot, as in JavaScript - a literal, a typed one, a class
// instance, an array. Not -mm=own: there it is the "second owner" error (tests/own_library_call_errors/new_array_fill_*),
// which an object literal made a crash ("null operand found")
class P { constructor(public n: number) {} }
function main() {
    const objects = new Array(2).fill({ n: 0 });
    objects[0].n = 5;
    assert(objects[1].n == 5, "one object literal in every slot");
    const typed = new Array<{ n: number }>(2).fill({ n: 1 });
    assert(typed[1].n == 1, "typed object");
    const instances = new Array(2).fill(new P(1));
    instances[0].n = 7;
    assert(instances[1].n == 7, "one class instance");
    const arrays = new Array(2).fill([1, 2]);
    arrays[0].push(3);
    assert(arrays[1].length == 3, "one array");
    print("done.");
}
