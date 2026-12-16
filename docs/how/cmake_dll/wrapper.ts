// for callers that are not tslang: @dllexport keeps the name as it is written
@dllexport
export function adder(a = 0, b = 0) {
    return a + b;
}
