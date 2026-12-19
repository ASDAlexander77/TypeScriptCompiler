// A function given its properties by Object.assign that reads them itself, through its own const (#1937): the
// const's type can't be known inside the function made for it - "can't resolve name: c". It is the expando form,
// `const c = () => ++c.count; c.count = 0;`, in a function's body and at the top level.
const counter = Object.assign(() => ++counter.count, { count: 0 });

function main() {
    const c = Object.assign(() => ++c.count, { count: 0, step: 1 });
    c();
    c();
    assert(c.count == 2, "a local const");
    assert(c.step == 1, "its other property");

    counter();
    assert(counter.count == 1, "a top-level const");
    print("done.");
}
