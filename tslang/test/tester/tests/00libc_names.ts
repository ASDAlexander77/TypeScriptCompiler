// #1561: functions of the program named as libc's are the program's own: in a Linux executable they took libc's place, and the
// collector called `read` before main
function read(o: { f: number }) { return o.f; }

function write(s: string) { return s.length; }

function open(n: number) { return n + 1; }

function close(n: number) { return n - 1; }

function main() {
    assert(read({ f: 1.5 }) == 1.5 && write("abc") == 3 && open(1) == 2 && close(1) == 0, "called");
    print("done.");
}
