// A chain of catch and finally whose handlers capture other variables: each handler is its own function (#2773)
let got = "";
function put(text: string) { got += text + ";"; }
const five = async () => 5;
async function failing(): Promise<number> { throw new Error("no"); }

async function main() {
    let n = 0;
    const a = await five().catch(() => 7).finally(() => { n++; });
    put(`${a} ${n}`);
    const b = await failing().catch(() => 7).finally(() => { n++; });
    put(`${b} ${n}`);
    const c = await failing().catch((e: Error) => { n += 10; return 8; }).catch(() => 9);
    put(`${c} ${n}`);
    const last = five().catch(() => 7).finally(() => { n++; });
    put(`${await last} ${n}`);
    const seen: string[] = [];
    const d = await Promise.resolve(5).then(x => { if (x > 4) throw new Error("big" + x); return "small"; })
        .catch((e: Error) => e.message).finally(() => { seen.push("z"); });
    put(`${d} ${seen.length}`);
    assert(got == "5 1;7 2;8 12;5 13;big5 1;", got);
    console.log("done.");
}
main();
