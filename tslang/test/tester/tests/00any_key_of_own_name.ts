// `const m = e.m` of an `any` in a block at the top level: a variable of the name of the key read (#1711)

class Failure {
    constructor(public text: string) {
    }
}

const e: any = { m: 5 };
{
    const m = e.m;
    assert(m == 5, "a block");
}

{
    const { m } = e;
    assert(m == 5, "taken apart");
}

for (let i = 0; i < 2; i++) {
    const m = e.m;
    assert(m == 5, "a loop");
}

try {
    throw new Failure("f");
} catch ({ text }) {
    assert(text == "f", "caught");
}

print("done.");
