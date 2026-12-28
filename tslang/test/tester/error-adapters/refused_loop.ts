// What the library's adapters throw leaves nothing on the heap: each error refuses three writes and a delete by key. The
// program boxes no object of its own, so of the adapters of objects it runs the library's alone (write_loop.ts makes one,
// of its `cause`).
const N = 2000;

function put(e: any, key: string, value: any): void {
    e[key] = value;
}

function main() {
    let refused = 0;
    for (let i = 0; i < N; i++) {
        try {
            throw new RangeError("message-" + i);
        } catch (e: any) {
            try {
                put(e, "nokey-" + i, "value-" + i);
            } catch (x) {
                refused++;
            }

            try {
                e["other-" + i] = "value-" + i;
            } catch (x) {
                refused++;
            }

            try {
                delete e["mess" + "age-" + i];
            } catch (x) {
                refused++;
            }

            try {
                put(e, "message", i);
            } catch (x) {
                refused++;
            }
        }
    }

    console.log(refused);
    console.log("ALL DONE");
}
