// A top-level variable typed `any` given an anonymous function or an arrow: the function, named after the
// variable, took the global's symbol ("redefinition of symbol named 'f'", #1934)
const f: any = function () {
    return 5;
};

const g: any = () => 7;

let h: any = function (x: number) {
    return x * 2;
};

function main() {
    assert(typeof f == "function" && typeof g == "function" && typeof h == "function");
    h = 3;
    assert(typeof h != "function");
    print("done.");
}
