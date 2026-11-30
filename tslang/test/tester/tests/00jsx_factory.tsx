/** @jsx h */
/** @jsxFrag Fragment */
// JSX with a factory of the program's own (the classic runtime, tsc's "jsx": "react"): an element is
// h(tag, props, ...children). Tags, attributes, text white space and entities, children, fragments,
// components, `this` and captured locals inside JSX. The expected text is what tsc + Node print.
const Fragment = "#fragment";

class VNode {
    constructor(public tag: string, public props: any, public children: any[]) {
    }

    render(): string {
        let s = "";
        for (const c of this.children) {
            s += renderChild(c);
        }

        if (this.tag == Fragment) {
            return s;
        }

        let attrs = "";
        if (this.props != null) {
            for (const k in this.props) {
                attrs += " " + k + "=" + renderChild(this.props[k]);
            }
        }

        return "<" + this.tag + attrs + ">" + s + "</" + this.tag + ">";
    }
}

function renderChild(c: any): string {
    const t = typeof c;
    if (t == "string") return "[" + (c as string) + "]";
    // (an integer literal is an s32 here: its `typeof` through `any` says so)
    if (t == "number" || t == "s32") return "" + (c as number);
    if (t == "boolean") return (c as boolean) ? "true" : "false";
    if (t == "function") return "fn";
    return (c as VNode).render();
}

function h(tag: string | ((props: any, children: any[]) => VNode), props: any, ...children: any[]): VNode {
    if (typeof tag === "string") {
        return new VNode(tag, props, children);
    }

    return tag(props, children);
}

function Greet(props: any, children: any[]): VNode {
    return <b class="greet">hello {props.who}{...children}</b>;
}

namespace UI {
    export function Button(props: any, children: any[]): VNode {
        return <button>{props.label}</button>;
    }
}

class Page {
    title = "T";

    view() {
        return <h1 id="title">{this.title}</h1>;
    }
}

function check(actual: string, expected: string) {
    print(actual);
    assert(actual == expected, "expected " + expected);
}

function main() {
    // tags: a lowercase name or one with a `-` is a string, `a:b` too; a capitalized or dotted name is a value
    check((<div />).render(), "<div></div>");
    check((<my-el />).render(), "<my-el></my-el>");
    check((<svg:rect />).render(), "<svg:rect></svg:rect>");
    check((<Greet who="bob" />).render(), "<b class=[greet]>[hello ][bob]</b>");
    check((<Greet who="ann"><i>!</i></Greet>).render(), "<b class=[greet]>[hello ][ann]<i>[!]</i></b>");
    check((<UI.Button label="ok" />).render(), "<button>[ok]</button>");
    check(new Page().view().render(), "<h1 id=[title]>[T]</h1>");

    // attributes: none is true, a string's entities are decoded, any expression, hyphenated and namespaced
    // names, an element, spreads (a literal's properties inline)
    const n = 7;
    const extra = { role: "note", tabIndex: 2 };
    check((<input disabled value="a &amp; b &quot;c&quot;" size={n * 2} />).render(),
          "<input disabled=true value=[a & b \"c\"] size=14></input>");
    check((<a data-id="7" xml:lang="en" on={() => n} />).render(), "<a data-id=[7] xml:lang=[en] on=fn></a>");
    check((<x icon=<b /> />).render(), "<x icon=<b></b>></x>");
    check((<p {...extra} id="z" {...{ k: 1 }} />).render(), "<p role=[note] tabIndex=2 id=[z] k=1></p>");

    // text: one line keeps its white space; lines are trimmed and joined by one space; white space with a
    // line break is no child
    check((<p>  a  b  </p>).render(), "<p>[  a  b  ]</p>");
    check((
        <p>
            line one
            line two
        </p>).render(), "<p>[line one line two]</p>");
    check((
        <p>
            <i>x</i>
            <i>y</i>
        </p>).render(), "<p><i>[x]</i><i>[y]</i></p>");
    check((<p><i>x</i> <i>y</i></p>).render(), "<p><i>[x]</i>[ ]<i>[y]</i></p>");
    check((<p>a &amp; b &lt;c&gt; &#65;&#x42; &copy; &foo; & z</p>).render(), "<p>[a & b <c> AB © &foo; & z]</p>");
    check((<p>&#x1F600;&nbsp;</p>).render(), "<p>[\u{1F600} ]</p>");

    // children: an expression, `{}` and a comment are none, an explicit " " is one, a spread is many
    const items = ["a", "b"];
    check((<ul>{}{/* none */}{" "}{...items.map((i) => <li>{i}</li>)}</ul>).render(), "<ul>[ ]<li>[a]</li><li>[b]</li></ul>");
    const base = 10;
    const mk = (k: number) => <i>{k + base}</i>;
    check(mk(5).render(), "<i>15</i>");

    // a fragment: the fragment factory's tag, null props
    check((<><b>1</b>2</>).render(), "<b>[1]</b>[2]");

    // in a loop, with values made at run time
    let total = 0;
    for (let i = 0; i < 100; i++) {
        total += (<li key={"k" + i}>{"v" + i}</li>).render().length;
    }

    print(total);
    assert(total == 2380, "in a loop");

    print("done.");
}
