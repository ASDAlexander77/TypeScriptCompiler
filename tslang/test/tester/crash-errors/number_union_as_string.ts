function a(v: number | null) { const s: string = v; return s; }
function b(v: number | undefined) { const s: string = v; return s; }
function take(s: string) { print(s); }
function c(v: number | null) { take(v); }
function d(v: string | null): number { return v; }
print(a(1), b(1), d("1"));
c(1);
