type J = number | boolean | { [k: string]: Missing };
function e(j: J): number {
    if (j == null || typeof j != "object") return;
    if (j) <number>((x) => a, 1);
    Object.values(j);
}
