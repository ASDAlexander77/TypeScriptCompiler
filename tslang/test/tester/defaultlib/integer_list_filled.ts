// `fill` of a list of whole numbers: the value is made one of its elements (#2884: the fraction's bits were stored as an integer)
function main() {
    const counts = Array(3).fill(0);
    counts[1] += 2;
    counts.fill(7, 2);
    assert(counts.join() == "0,2,7", "whole numbers");
    const half = 3.5;
    counts.fill(half);
    assert(counts.join() == "3.5,3.5,3.5", "a list a fraction goes into is one of numbers (#2911)");
    const exact: number[] = Array(2).fill(0);
    exact.fill(half);
    assert(exact.join() == "3.5,3.5", "a list declared of numbers keeps it");
    const made = Array.from({ length: 3 }, (_, i) => i * 2);
    made.fill(9, 0, 1);
    assert(made.join() == "9,2,4", "Array.from");
    print("done.");
}
main();
