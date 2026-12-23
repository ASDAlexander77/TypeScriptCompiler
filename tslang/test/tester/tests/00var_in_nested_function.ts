// A `var` in a nested function is that function's, whatever the block around the function declares by the name (#2407)
let calls = 0;

function outer(n: number) {
    let x = 1;
    const text = "outer";
    class Box { v = 1; }

    function inner(m: number) {
        var x = m + 2;
        var text = "inner";
        for (var calls = 0; calls < 2; calls++) x += calls;
        return `${text} ${x}`;
    }

    class Counter {
        static make() {
            var x = 10;
            return x;
        }
        get() {
            var text = 5;
            return text;
        }
    }

    const arrow = () => {
        var x = 20;
        return x;
    };

    {
        let y = 3;
        function deep() {
            var y = 4;
            return y;
        }
        assert(y == 3);
        assert(deep() == 4);
    }

    assert(inner(n) == "inner 8");
    assert(Counter.make() == 10);
    assert(new Counter().get() == 5);
    assert(arrow() == 20);
    assert(new Box().v == 1);
    assert(x == 1);
    assert(text == "outer");
}

function main() {
    outer(5);
    calls++;
    assert(calls == 1);
    print("done.");
}
