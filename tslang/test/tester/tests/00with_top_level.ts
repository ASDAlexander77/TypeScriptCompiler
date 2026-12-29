// `with` as the only statement of a file that runs: the file had no code to run, and the program crashed (#2701)
const o = { q: 1 };
with (o) { q = q + 1; assert(q == 2); print("done."); }
