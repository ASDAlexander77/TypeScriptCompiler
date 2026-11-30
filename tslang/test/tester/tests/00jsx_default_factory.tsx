// JSX with no `@jsx` comment and no option: the factory is React.createElement and a fragment's tag
// React.Fragment, as tsc's "jsx": "react" has them. Here `React` is a namespace of the program's own
// whose factory renders HTML text: children are strings.
// JSX inside an async function (an `await` in it), a generator (a `yield` around it) and a generic.
namespace React {
    export const Fragment = "";

    export function createElement(tag: string, props: any, ...children: string[]): string {
        let s = "";
        for (const c of children) {
            s += c;
        }

        if (tag == Fragment) {
            return s;
        }

        let attrs = "";
        if (props != null) {
            for (const k in props) {
                attrs += " " + k + "=\"" + (props[k] as string) + "\"";
            }
        }

        return "<" + tag + attrs + ">" + s + "</" + tag + ">";
    }
}

async function load(name: string) {
    return "<" + name + ">";
}

async function page(name: string) {
    return <main title={name}>{await load(name)}</main>;
}

function* rows(n: number) {
    for (let i = 0; i < n; i++) {
        yield <tr>{"r" + i}</tr>;
    }
}

function wrap<T>(value: T, show: (v: T) => string) {
    return <span>{show(value)}</span>;
}

function check(actual: string, expected: string) {
    print(actual);
    assert(actual == expected, "expected " + expected);
}

async function main() {
    check(<p id="a" class="b">text</p>, "<p id=\"a\" class=\"b\">text</p>");
    check(<><b>x</b>y</>, "<b>x</b>y");
    check(await page("home"), "<main title=\"home\"><home></main>");

    let table = "";
    for (const row of rows(3)) {
        table += row;
    }

    check(table, "<tr>r0</tr><tr>r1</tr><tr>r2</tr>");
    check(wrap(42, (v) => "n" + v), "<span>n42</span>");
    print("done.");
}
