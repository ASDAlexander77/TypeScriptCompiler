@kernel
function first(i: int, a: f16[], b: f16[], t: f16[]) {
    t[i] = a[i] * 2 + b[i];
}

@kernel
function second(i: int, t: f16[], out: f16[]) {
    out[i] = t[i] > 0 ? t[i] : t[i] * 0.25;
}

function grouped(a: f16[], b: f16[], t: f16[], out: f16[]) {
    // one group: names, numbers and x.length
    npuLaunch(first, a.length, a, b, t);
    npuLaunch(second, 4, t, out);
    npuRun(out, (p) => p * 2, [t, 2, 2]);
}

function alone(a: f16[], b: f16[], t: f16[], out: f16[]) {
    // no group: the second's n reads a result of the first
    npuLaunch(first, 4, a, b, t);
    npuLaunch(second, <int>t[0], t, out);
}

function main() {
    const a: f16[] = [1, 2, 3, 4];
    const b: f16[] = [1, 1, 1, 1];
    const t: f16[] = [0, 0, 0, 0];
    const out: f16[] = [0, 0, 0, 0];
    grouped(a, b, t, out);
    alone(a, b, t, out);
}
