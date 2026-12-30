// X.from of a typed array class: an object with a length, a Set, a Map's keys, a generator, with and without a map (#2775)
function check(got: string, want: string) { assert(got == want, got); }
function* halves() { yield 1.5; yield 2.5; }
const m = new Map([[1, 10], [2, 20]]);
check(Float64Array.from({ length: 4 }, (_, i) => i / 2).join(), "0,0.5,1,1.5");
check(Int32Array.from({ length: 3 }).join(), "0,0,0");
check(Uint8Array.from(new Set([3, 300])).join(), "3,44");
check(Uint8ClampedArray.from(new Set([-4, 999])).join(), "0,255");
check(Float32Array.from(halves()).join(), "1.5,2.5");
check(Float64Array.from(halves(), x => x * 2).join(), "3,5");
check(Int16Array.from(m.keys()).join(), "1,2");
check(Int16Array.from(m.values(), v => v + 1).join(), "11,21");
check(Uint16Array.from(new Uint8Array([7, 8])).join(), "7,8");
check(Uint8Array.from(Int32Array.of(1, 256), x => x + 1).join(), "2,1");
check(Int8Array.from([1, 2]).join(), "1,2");
check(Float64Array.from([1, 2], x => x / 4).join(), "0.25,0.5");
console.log("done.");
