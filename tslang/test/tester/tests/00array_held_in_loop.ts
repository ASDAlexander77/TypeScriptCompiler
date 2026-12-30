// An array whose last use is a loop that reads it at an index that is not the loop's counter (#2735): the machine code
// kept only `array + 8 * i`, soon past the array, and the collector freed what the loop still read.
class Text { text = ""; add(x: string) { this.text += x; return this.text.length; } }

function make(n: number): Text[] { const l: Text[] = []; for (let i = 0; i < n; i++) l.push(new Text()); return l; }
function numbers(n: number): number[] { const l: number[] = []; for (let i = 0; i < n; i++) l.push(i); return l; }
// what a freed block is soon used for
let junk = 0;
function churn(i: number) { const a: number[] = []; for (let k = 0; k < 40; k++) a.push(-1000 - k); junk += a.length + i % 2; }

function modulo(n: number): number { const l = make(10); let s = 0; for (let i = 0; i < n; i++) s = l[i % 10].add("ab"); return s; }
function masked(n: number): number { const l = make(8); let s = 0; for (let i = 0; i < n; i++) s = l[i & 7].add("ab"); return s; }
function backward(n: number): number { const l = numbers(n); let s = 0; for (let i = 0; i < n; i++) { churn(i); s += l[n - 1 - i]; } return s; }
function scaled(n: number): number { const l = numbers(n * 2); let s = 0; for (let i = 0; i < n; i++) { churn(i); s += l[i * 2 + 1] - l[i * 2]; } return s; }
function wrapped(n: number): number { const l = numbers(7); let s = 0; for (let i = 0; i < n; i++) { churn(i); s += l[(i * 3 + 1) % 7]; } return s; }
function nested(n: number): number {
    const l = numbers(100); let s = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < 10; j++) { churn(j); s += l[(i % 10) * 10 + j]; }
    return s;
}
function rows(n: number): number {
    const l: number[][] = []; for (let i = 0; i < 10; i++) l.push(numbers(10)); let s = 0;
    for (let i = 0; i < n; i++) { churn(i); s += l[i % 10][(i + 3) % 10]; }
    return s;
}
function leaves(n: number): number { const l = numbers(9); let s = 0, i = 0; while (true) { churn(i); s += l[i % 9]; if (++i >= n) break; if (s < 0) return -1; } return s; }
function letters(n: number): number { let t = ""; for (let i = 0; i < 40; i++) t += "abcd"; let s = 0; for (let i = 0; i < n; i++) { churn(i); if (t[(i * 5) % 160] == "b") s++; } return s; }
function two(n: number): number { const a = numbers(6), b = numbers(5); let s = 0; for (let i = 0; i < n; i++) { churn(i); s += a[i % 6] * b[i % 5]; } return s; }

function main() {
    for (let k = 0; k < 3; k++) {
        assert(modulo(20000) == 4000, "modulo");
        assert(masked(16000) == 4000, "masked");
        assert(backward(20000) == 199990000, "backward");
        assert(scaled(20000) == 20000, "scaled");
        assert(wrapped(21000) == 63000, "wrapped");
        assert(nested(2000) == 990000, "nested");
        assert(rows(20000) == 90000, "rows");
        assert(leaves(18000) == 72000, "leaves");
        assert(letters(16000) == 4000, "letters");
        assert(two(30000) == 150000, "two");
    }
    print("done.");
}
