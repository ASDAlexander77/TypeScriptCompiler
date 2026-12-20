// The library library-print-order.cmake builds: its print() writes with the program's stdout (#1997)
export function twice(x: number) {
    print("in library", x);
    return x * 2;
}
