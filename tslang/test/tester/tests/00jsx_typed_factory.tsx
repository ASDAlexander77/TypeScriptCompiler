/** @jsx h */
/** @jsxFrag Group */
// JSX with a typed factory: no `any`, so it compiles under every memory model, -mm=own too. Tags are strings,
// props one known shape or null, children strings; the factory renders HTML text.
const Group = "";

type Props = { id: string };

function h(tag: string, props: Props | null, ...children: string[]): string {
    let s = "";
    for (const c of children) {
        s += c;
    }

    if (tag == Group) {
        return s;
    }

    const id = props != null ? " id=" + props.id : "";
    return "<" + tag + id + ">" + s + "</" + tag + ">";
}

function item(n: number): string {
    return <li id={"i" + n}>{"item " + n}</li>;
}

function main() {
    const list = <ul id="list">{item(1)}{item(2)}</ul>;
    print(list);
    assert(list == "<ul id=list><li id=i1>item 1</li><li id=i2>item 2</li></ul>", "a list");

    const group = <><b>x</b> and <i>y</i></>;
    print(group);
    assert(group == "<b>x</b> and <i>y</i>", "a fragment");

    // in a loop, with values made at run time
    let length = 0;
    for (let i = 0; i < 1000; i++) {
        length += (<p id={"p" + i}>{"text " + i}</p>).length;
    }

    print(length);
    assert(length == 22780, "in a loop");
    print("done.");
}
