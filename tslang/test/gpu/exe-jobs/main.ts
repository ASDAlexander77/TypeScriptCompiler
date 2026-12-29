// GPU kernels in two modules, built at the same time (exe-jobs.cmake). Compiled and linked, not run
import { scaled } from "./first";
import { sum } from "./second";

function main() {
    const a: float[] = [1, 2, 3];
    scaled(a);

    const b: number[] = [1, 2, 3];
    const sums: number[] = [0];
    sum(b, sums);
    print(a[0], sums[0]);
}
