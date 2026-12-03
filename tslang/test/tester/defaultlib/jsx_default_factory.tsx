// JSX with no factory named and none declared: an element is a call of the default library's `h` (__jsx_h),
// which makes a JsxElement that prints as HTML. A tag that is a function is a component, called with what its
// parameters take (none, the attributes, the attributes and the children); what it returns that is no element
// is a fragment of it. Arrays among the children are flattened; null, undefined and booleans left out; text
// and attribute values escaped.

function Item(props: { name: string }) {
    return <li class="item">{props.name}</li>;
}

function Card(props: { title: string }, children: any[]) {
    return <section><h2>{props.title}</h2>{children}</section>;
}

function Rule() {
    return <hr />;
}

function Count(props: { n: int }) {
    return "n=" + props.n;
}

function check(actual: string, expected: string) {
    print(actual);
    assert(actual == expected, "expected " + expected);
}

function main() {
    check(String(<div />), "<div></div>");

    const names = ["a", "b<c"];
    const shown = false;
    const page = <Card title="T &amp; U">
        <ul id="list" hidden={false} disabled>{names.map(n => <Item name={n} />)}</ul>
        {shown && <b>never</b>}{null}
        <Rule /><Count n={7} />
        <>x{1}y</>
        <input value={"q\"r"} className="c" />
    </Card>;

    check(`${page}`, "<section><h2>T &amp; U</h2><ul id=\"list\" disabled><li class=\"item\">a</li>"
        + "<li class=\"item\">b&lt;c</li></ul><hr>n=7x1y<input value=\"q&quot;r\" class=\"c\"></section>");

    // the component's element itself, its children as given
    assert(page.tag == "section", "the component's element");
    assert(page.children.length == 6, "six children");
    print("done.");
}
