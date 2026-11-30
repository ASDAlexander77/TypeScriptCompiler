// An object literal with a function written in it (`{ n: 1, f: () => 0 }`) is an object, not a tuple: the
// function takes it as `this`. Boxed into `any`, its keys are read through the adapter of its type, as a
// tuple's are; it had none ("the keys of the value in the value of type any are not known"). It is the
// shape of a props object with an event handler (`h("button", { tabIndex: 3, onClick: () => ... })`).
let clicks = 0;

type Node = { tag: string, props: any };

function h(tag: string, props: any): Node {
    return { tag: tag, props: props };
}

function throws(f: () => void) {
    try {
        f();
    } catch (e) {
        return true;
    }

    return false;
}

function main() {
    // boxed where it is written
    const p: any = { tabIndex: 3, label: "ok", onClick: () => { clicks++; } };
    assert(p.tabIndex == 3, "a number key");
    assert(p.label == "ok", "a string key");
    assert(p["tabIndex"] == 3, "an element access");
    assert("onClick" in p && !("other" in p), "in");
    assert(typeof p.other == "undefined", "a key it has not got");

    // its function, called through the `any`
    const click = p.onClick as () => void;
    click();
    assert(clicks == 1, "the function read through any");

    // its keys
    let keys = "";
    for (const k in p) keys += k + ",";
    assert(keys == "tabIndex,label,onClick,", "for...in");

    // an object is no copy: a write through the `any` changes it
    p.tabIndex = 4;
    assert(p.tabIndex == 4, "a write");
    assert(throws(() => { p.other = 1; }), "a key it has not got can't be written");

    // boxed as an argument, read off a field of what it was stored in
    const b = h("button", { tabIndex: 7, onClick: () => { clicks += 10; } });
    assert(b.props.tabIndex == 7, "a key through a parameter");
    (b.props.onClick as () => void)();
    assert(clicks == 11, "the function through a parameter");

    // in a loop, with values made at run time
    for (let i = 0; i < 100; i++) {
        const o: any = { n: i, s: "v" + i, f: () => i };
        assert(o.n == i && o.s == "v" + i, "in a loop");
    }

    print("done.");
}
