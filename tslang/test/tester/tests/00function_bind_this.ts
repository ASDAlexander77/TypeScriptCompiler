// `f.bind(obj)` of a function value (#1970): a function that declares `this` - a function expression, a function
// declaration - is bound to `obj`, as a method value is to its object; any other function ignores it and is itself.
// Not -mm=own, where the bound value is a second reference to the object.
class Counter {
    n = 1;
    make() {
        return function (this: Counter) {
            return this.n + 1;
        }.bind(this);
    }
}

function main() {
    const f = new Counter().make();
    assert(f() == 2, "a function expression bound to the object it is made in");

    function g(this: { k: number }, a: number) {
        return this.k + a;
    }
    assert(g.bind({ k: 10 })(5) == 15, "a function declaration");

    const add = (a: number, b: number) => a + b;
    assert(add.bind(null)(2, 3) == 5, "a function with no this");
    print("done.");
}
