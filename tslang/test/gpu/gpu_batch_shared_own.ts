// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md, stage 3): arrays a gpuBatch keeps, dropped inside it
// by the default library - the last handles of `Shared<number[]>` go in a `Map`'s `clear`. The Map's code is made in
// this module (it is generic), so its frees tell the runtime, which forgets each array; the 50 arrays made after get
// the GPU's work of their own. It prints `bad 0`; TSLANG_GPU_PROFILE=1 shows the batch ending with 50 arrays.
//
//   tslang --emit=exe -mm=own gpu_batch_shared_own.ts -o gpu_batch_shared_own.exe

@kernel
function fill(i: int, xs: number[], v: number) {
    xs[i] = xs[i] + v;
}

function main() {
    const n: int = 4096;
    const store = new Map<number, Shared<number[]>>();
    let bad = 0;
    gpuBatch(() => {
        for (let r = 0; r < 50; r++) {
            const a: number[] = [];
            for (let i = 0; i < n; i++) a.push(0);
            const sa = new Shared(a);
            gpuLaunch(fill, n, sa.value, 1);
            store.set(r, sa);
        }
        // the last handles go inside the default library's Map
        store.clear();
        for (let r = 0; r < 50; r++) {
            const b: number[] = [];
            for (let i = 0; i < n; i++) b.push(100);
            const sb = new Shared(b);
            gpuLaunch(fill, n, sb.value, 2);
            store.set(1000 + r, sb);
        }
    });
    for (let r = 0; r < 50; r++) {
        const b = store.get(1000 + r)!;
        for (let i = 0; i < n; i++) if (b.value[i] != 102) bad++;
    }
    print("bad", bad);
}
