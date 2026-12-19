// JSON.parse given to an interface whose fields are arrays or objects (#1939): an array of strings, numbers or booleans
// is read element by element, and an object of them field by field. A string[] field read as empty strings, a
// number[] one as garbage, and an object field threw "the value is not an object of type '{x:number}'".
interface Item {
    id: number;
    tags: string[];
}

interface Point {
    name: string;
    vals: number[];
    flags: boolean[];
    pos: { x: number; y: number; label: string };
}

function main() {
    const it: Item = JSON.parse('{"id":1,"tags":["a","b"]}');
    assert(it.tags.length == 2 && it.tags.join("+") == "a+b" && it.tags[0] == "a", "string[] field");

    const p: Point = JSON.parse('{"name":"n","vals":[1.5,2],"flags":[true,false],"pos":{"x":1,"y":2.5,"label":"L"}}');
    assert(p.vals[0] + p.vals[1] == 3.5 && !p.flags[1], "number[] and boolean[] fields");
    assert(p.pos.x + p.pos.y == 3.5 && p.pos.label == "L", "object field");

    const items: Item[] = JSON.parse('[{"id":1,"tags":["a","b"]},{"id":2,"tags":[]}]');
    assert(items.length == 2 && items[0].tags.join() == "a,b" && items[1].tags.length == 0, "an array of them");

    print("done.");
}
