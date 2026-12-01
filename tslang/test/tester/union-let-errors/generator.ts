function* g(c: boolean) {
    let v: number[] | string;
    if (c) { v = "a"; }
    yield typeof v;
}
