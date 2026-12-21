// A JSON.parse object cast to an object type of numbers, booleans and strings: under -mm=own it threw "Can't cast from
// any: the value is not an object of type" - the dictionary JSON.parse makes is read by the type's field names (#2061).
function main() {
    const o: any = JSON.parse('{"a":1,"s":"x","b":true}');
    const t = <{ a: number; s: string; b: boolean }>o;
    assert(t.a == 1 && t.s == "x" && t.b, "fields");
    assert(JSON.stringify(<{ a: number }>o) == '{"a":1}', "stringify of the cast");
    for (let i = 0; i < 3; i++) {
        const p: any = JSON.parse('{"n":' + i + ',"name":"p' + i + '"}');
        const q = <{ n: number; name: string }>p;
        assert(q.n == i && q.name == "p" + i, "in a loop");
    }

    print("done.");
}
