// What reading an error through any leaves on the heap: N of them thrown, read and dropped. error-adapters-defaultlib.cmake
// makes N larger where it measures the memory.
const N = 2000;

function main() {
    let kept: any = undefined;
    let total = 0;
    for (let i = 0; i < N; i++) {
        try {
            throw new RangeError("e" + i);
        } catch (e: any) {
            const text: string = e["message"];
            total += text.length;
            for (const k in e) {
                total += k.length;
            }

            if ("name" in e) {
                total++;
            }

            if (i % 1000 == 0) {
                kept = e;
            }
        }
    }

    console.log(total, kept["message"]);
    console.log("ALL DONE");
}
