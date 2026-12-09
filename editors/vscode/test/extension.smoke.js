'use strict';

// Runs the extension against a real compiler with a stand-in for the `vscode` module:
//   node editors/vscode/test/extension.smoke.js <path to tslang> [-mm=own]
// It opens files from a temporary folder, waits for the checks and compares the diagnostics.

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const Module = require('module');

const compiler = process.argv[2];
if (!compiler) {
    console.log('usage: node extension.smoke.js <path to tslang>');
    process.exit(2);
}

// ---- a small stand-in for the parts of the VS Code API the extension uses ----
class Position {
    constructor(line, character) {
        this.line = line;
        this.character = character;
    }
    translate(lines, characters) {
        return new Position(this.line + lines, this.character + characters);
    }
}
class Range {
    constructor(start, end) {
        this.start = start;
        this.end = end;
    }
}
class Uri {
    constructor(fsPath) {
        this.fsPath = fsPath;
        this.scheme = 'file';
    }
    static file(p) {
        return new Uri(path.resolve(p));
    }
    static parse(text) {
        return new Uri(text.replace(/^file:\/\//, ''));
    }
    toString() {
        return 'file://' + this.fsPath;
    }
}
class Diagnostic {
    constructor(range, message, severity) {
        Object.assign(this, { range, message, severity });
    }
}
class TextDocument {
    constructor(fileName, text) {
        this.fileName = fileName;
        this.uri = Uri.file(fileName);
        this.languageId = 'typescript';
        this.text = text;
    }
    getText() {
        return this.text;
    }
    validatePosition(p) {
        const lines = this.text.split('\n');
        const line = Math.min(p.line, lines.length - 1);
        return new Position(line, Math.min(p.character, lines[line].length));
    }
    getWordRangeAtPosition(p) {
        const lineText = this.text.split('\n')[p.line] || '';
        let start = p.character;
        let end = p.character;
        while (start > 0 && /\w/.test(lineText[start - 1])) start--;
        while (end < lineText.length && /\w/.test(lineText[end])) end++;
        return end > start ? new Range(new Position(p.line, start), new Position(p.line, end)) : undefined;
    }
}

const listeners = {};
const published = new Map();
let config = { args: process.argv.slice(3), env: {}, timeout: 60000 };
const vscode = {
    Position,
    Range,
    Uri,
    Diagnostic,
    DiagnosticSeverity: { Error: 0, Warning: 1 },
    DiagnosticRelatedInformation: class {
        constructor(location, message) {
            Object.assign(this, { location, message });
        }
    },
    Location: class {
        constructor(uri, range) {
            Object.assign(this, { uri, range });
        }
    },
    languages: {
        createDiagnosticCollection: () => ({
            set: (uri, list) => published.set(uri.fsPath, list),
            dispose() {},
        }),
    },
    window: {
        createOutputChannel: () => ({ appendLine: (l) => process.env.SMOKE_VERBOSE && console.log('  [out] ' + l), show() {}, dispose() {} }),
        showWarningMessage: (m) => {
            console.log('  [warning] ' + m);
            return Promise.resolve(undefined);
        },
        activeTextEditor: undefined,
    },
    workspace: {
        textDocuments: [],
        getWorkspaceFolder: () => undefined,
        getConfiguration: () => ({ get: (key, fallback) => (key in config ? config[key] : fallback) }),
    },
    commands: { registerCommand: () => ({ dispose() {} }), executeCommand() {} },
};
for (const event of ['Open', 'Save', 'Change', 'Close']) {
    vscode.workspace[`onDid${event}TextDocument`] = (f) => ((listeners[event] = f), { dispose() {} });
}
vscode.workspace.onDidChangeConfiguration = (f) => ((listeners.Config = f), { dispose() {} });

const load = Module._load;
Module._load = function (request, ...rest) {
    return request === 'vscode' ? vscode : load.call(this, request, ...rest);
};
const extension = require('../extension');
config.path = compiler;
extension.activate({ subscriptions: [] });

// ---- the checks ----
const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'tslang-vscode-'));
function open(name, text) {
    const document = new TextDocument(path.join(folder, name), text);
    fs.writeFileSync(document.fileName, text);
    vscode.workspace.textDocuments.push(document);
    published.delete(document.fileName);
    listeners.Open(document);
    return document;
}
async function settled(document) {
    const deadline = Date.now() + 60000;
    while (!published.has(document.fileName)) {
        if (Date.now() > deadline) throw new Error('no diagnostics for ' + document.fileName);
        await new Promise((r) => setTimeout(r, 50));
    }
    return published.get(document.fileName);
}
function summary(list) {
    return list.map((d) => `${d.range.start.line + 1}:${d.range.start.character + 1} ${['error', 'warning'][d.severity]} ${d.message}`);
}

const cases = [];
function test(name, body) {
    cases.push({ name, body });
}

test('clean file: no diagnostics', async () => {
    const d = open('clean.ts', 'function main() {\n  print("hi");\n}\n');
    assert.deepStrictEqual(summary(await settled(d)), []);
});

test('error placed on the word', async () => {
    const d = open('bad.ts', 'function main() {\n  let a: string = 5;\n  print(a);\n}\n');
    const list = await settled(d);
    assert.deepStrictEqual(summary(list), ["2:19 error type '5' is not assignable to type 'string'"]);
    assert.strictEqual(list[0].source, 'tslang');
});

test('unsaved edit is checked, not the file on disk', async () => {
    const d = open('edit.ts', 'function main() {\n  print(1);\n}\n');
    assert.deepStrictEqual(summary(await settled(d)), []);
    d.text = 'function g(): number {\n  return "s";\n}\nfunction main() {\n  print(g());\n}\n';
    published.delete(d.fileName);
    listeners.Change({ document: d, contentChanges: [{}] });
    assert.deepStrictEqual(summary(await settled(d)), ['2:3 error type \'"s"\' is not assignable to type \'number\'']);
});

test('relative import resolves from the file\'s folder', async () => {
    fs.writeFileSync(path.join(folder, 'lib.ts'), 'export function f(): number { return 1; }\n');
    const d = open('uses.ts', 'import { f } from "./lib";\nfunction main() {\n  let s: string = f();\n}\n');
    const list = summary(await settled(d));
    assert.strictEqual(list.length, 1, list.join('\n'));
    assert.match(list[0], /^3:\d+ error /);
});

test('tsconfig.json "tslang" options are read', async () => {
    const sub = path.join(folder, 'own');
    fs.mkdirSync(sub);
    fs.writeFileSync(path.join(sub, 'tsconfig.json'), '{ "tslang": { "mm": "own" } }\n');
    // an error only -mm=own reports
    const text = fs.readFileSync(path.join(__dirname, '..', '..', '..', 'tslang', 'test', 'tester', 'own', 'own_err_alias_read_popped.ts'), 'utf8');
    const d = open(path.join('own', 'popped.ts'), text);
    const list = await settled(d);
    const errors = list.filter((x) => x.severity === 0);
    assert.ok(errors.length >= 1, summary(list).join('\n'));
    assert.ok(errors.some((x) => x.relatedInformation && x.relatedInformation.length > 0), 'a note became related information');
});

test('closing the file clears its diagnostics', async () => {
    const d = vscode.workspace.textDocuments.find((x) => x.fileName.endsWith('bad.ts'));
    listeners.Close(d);
    assert.deepStrictEqual(published.get(d.fileName), []);
});

test('a compiler that cannot be started is reported, not thrown', async () => {
    config.path = path.join(folder, 'no-such-tslang.exe');
    open('x.ts', 'function main() {}\n');
    await new Promise((r) => setTimeout(r, 500));
    config.path = compiler;
});

(async () => {
    let failures = 0;
    for (const { name, body } of cases) {
        try {
            await body();
            console.log(`ok   ${name}`);
        } catch (error) {
            failures++;
            console.log(`FAIL ${name}\n${error.stack}`);
        }
    }
    fs.rmSync(folder, { recursive: true, force: true });
    extension.deactivate();
    if (failures) {
        console.log(`${failures} failed`);
        process.exit(1);
    }
})();
