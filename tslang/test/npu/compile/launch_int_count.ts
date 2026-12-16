// npuLaunch: a count an if in a loop makes: small, so exact in the graph, where its 2^5 values each made would not fit
@kernel
function k(i: int, x: f16[], out: f16[]) {
    let hits = 0;
    for (let k = 0; k < 5; k++) {
        if (x[i + k] > 2) hits += 1;
    }
    out[i] = hits * 3;
}

function main() {
    const x: f16[] = [1, 2.5, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, out);
}
