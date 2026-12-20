// The imported module: the biggest file of the program, so a cold JIT cache run with --jit-jobs=1
// compiles it before pg_user.ts, which then declares it from its finished declarations, before
// discovery (predeclareCachedImports). The comment keeps it the biggest.
export class Shape {
    sides = 4;
}
