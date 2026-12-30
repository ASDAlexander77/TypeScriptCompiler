type V = (() => number) | string | null;
function show(v: V): string { return `${v}`; }
function orNull(v: (() => number) | null): string { return "x" + v; }
print(show("a"), orNull(null));
