// A GpuArray a function gives back as one that may be null, kept in a field of that type (#1659: -mm=own refused it)
@kernel
function inc(i: int, a: number[]) {
    a[i] = a[i] + 1;
}

class Holder {
    a: GpuArray<number> | null = null;
}

function make(n: number): GpuArray<number> | null {
    return n < 0 ? null : gpuArray([n]);
}

function main() {
    const h = new Holder();
    for (let i = 0; i < 6; i++) {
        h.a = make(i % 3 - 1);
        const g = h.a;
        if (g !== null) {
            gpuLaunch(inc, 1, g);
            print(gpuRead(g)[0]);
        }
    }

    h.a = null;
    print(h.a === null);
}
