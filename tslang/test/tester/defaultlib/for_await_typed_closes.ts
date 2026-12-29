// A `for await` left early closes a generator typed as one, or given as an AsyncIterable (#2671)
async function* numbers(n: number): AsyncGenerator<number> {
    try {
        for (let i = 0; i < n; i++) yield i;
    } finally {
        console.log("closed", n);
    }
}

async function* texts(n: number): AsyncIterable<string> {
    try {
        for (let i = 0; i < n; i++) yield "s" + i;
    } finally {
        console.log("closed", n);
    }
}

async function firstOf(it: AsyncIterable<number>) {
    for await (const x of it) {
        return x;
    }

    return -1;
}

async function firstText() {
    for await (const x of texts(5)) return x;
    return "";
}

async function main() {
    const first = await firstOf(numbers(4));
    console.log(first);
    const text = await firstText();
    console.log(text);
    let sum = 0;
    for await (const x of numbers(3)) sum += x;
    console.log(sum);
    console.log("done.");
}

main();
