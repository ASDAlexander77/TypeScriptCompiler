// What the library's adapters are given and give back, used after the error is gone: texts written to an error through
// any, those they replaced, and the errors the adapters throw.
const N = 2000;

function refusal(act: () => void): string {
    try {
        act();
    } catch (x: any) {
        return x["message"];
    }

    return "not refused";
}

function main() {
    const kept: string[] = [];
    let total = 0;
    let bad = 0;
    for (let i = 0; i < N; i++) {
        let before = "";
        let after = "";
        let cause = "";
        try {
            throw new RangeError("message-" + i, { cause: { tag: "cause-" + i } });
        } catch (e: any) {
            before = e["message"];
            const written = "written-" + i;
            e["mess" + "age".substring(0, 3)] = written;
            after = e["message"];
            e["message"] = after + "-again";
            cause = e["cause"]["tag"];
            if (written != after || e["message"] != "written-" + i + "-again") {
                bad++;
            }

            total += refusal(() => { e["line"] = written; }).length;
            total += refusal(() => { e["message"] = i; }).length;
            total += refusal(() => { e["key" + i] = written; }).length;
            total += refusal(() => { delete e["message"]; }).length;
            e["cause"] = written;
        }

        // blocks of the same sizes, where those of the error were
        const other = "zzzzzzz-" + i;
        const another = "yyyyyy-" + i;
        total += other.length + another.length;
        if (before != "message-" + i || after != "written-" + i || cause != "cause-" + i) {
            bad++;
        }

        if (i % 500 == 7) {
            kept.push(before);
            kept.push(after);
            kept.push(cause);
        }
    }

    console.log(kept.join());
    console.log(total, bad);
    console.log("ALL DONE");
}
