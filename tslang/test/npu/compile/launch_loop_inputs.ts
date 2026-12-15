// npuLaunch: a 7 x 7 blur reads 49 shifted arrays: more inputs than a graph takes (32)
@kernel
function blur7(i: int, x: f16[], out: f16[], w: int) {
    let s: f16 = 0;
    for (let dy = -3; dy <= 3; dy++) {
        for (let dx = -3; dx <= 3; dx++) {
            s += x[i + dy * w + dx];
        }
    }
    out[i] = s;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(blur7, 3, x, out, 8);
}
