'use strict';

// Shows tslang's errors and warnings in the editor: runs `tslang --emit=check -` on the text of a
// TypeScript document (unsaved edits included) and turns what it prints into diagnostics.

const vscode = require('vscode');
const childProcess = require('child_process');
const fs = require('fs');
const path = require('path');
const { parseCheckOutput } = require('./parse');

const LANGUAGES = new Set(['typescript', 'typescriptreact']);

let collection;
let output;
let missingCompilerShown = false;

// per document (its uri as text): { timer, child, generation }
const runs = new Map();
// diagnostics a check put on another file (an import): target uri -> (checked document uri -> list)
const elsewhere = new Map();

function settings(document) {
    return vscode.workspace.getConfiguration('tslang', document ? document.uri : undefined);
}

function wanted(document) {
    return (
        LANGUAGES.has(document.languageId) &&
        document.uri.scheme === 'file' &&
        !document.fileName.endsWith('.d.ts') &&
        settings(document).get('enable', true)
    );
}

function samePath(a, b) {
    const left = path.resolve(a);
    const right = path.resolve(b);
    return process.platform === 'win32' ? left.toLowerCase() === right.toLowerCase() : left === right;
}

// the nearest tsconfig.json above the file, not past its workspace folder
function findProjectFile(document) {
    const folder = vscode.workspace.getWorkspaceFolder(document.uri);
    const top = folder ? folder.uri.fsPath : path.parse(document.fileName).root;
    let directory = path.dirname(document.fileName);
    for (;;) {
        const candidate = path.join(directory, 'tsconfig.json');
        if (fs.existsSync(candidate)) {
            return candidate;
        }

        const parent = path.dirname(directory);
        if (samePath(directory, top) || parent === directory) {
            return undefined;
        }

        directory = parent;
    }
}

function argumentsFor(document) {
    const config = settings(document);
    const args = [];
    if (config.get('useProjectFile', true)) {
        const projectFile = findProjectFile(document);
        if (projectFile) {
            args.push('-p', projectFile);
        }
    }

    args.push('--emit=check', ...config.get('args', []), '-');
    return args;
}

function rangeAt(document, line, column) {
    const lineIndex = Math.max(0, line - 1);
    const position = new vscode.Position(lineIndex, Math.max(0, column - 1));
    if (!document) {
        return new vscode.Range(position, position.translate(0, 1));
    }

    const valid = document.validatePosition(position);
    const word = document.getWordRangeAtPosition(valid);
    if (word) {
        return word;
    }

    const end = document.validatePosition(valid.translate(0, 1));
    return new vscode.Range(valid, end);
}

const SEVERITY = {
    error: vscode.DiagnosticSeverity.Error,
    warning: vscode.DiagnosticSeverity.Warning,
};

// where a message points: the checked document, another file on disk, or (a name tslang made
// up, such as its own helpers) the top of the checked document with the place in the text
function placeOf(document, cwd, file) {
    if (file === null || file === '-' || samePath(path.resolve(cwd, file), document.fileName)) {
        return { uri: document.uri, document, prefix: '' };
    }

    const full = path.resolve(cwd, file);
    if (fs.existsSync(full)) {
        const uri = vscode.Uri.file(full);
        const open = vscode.workspace.textDocuments.find((d) => d.uri.toString() === uri.toString());
        return { uri, document: open, prefix: '' };
    }

    return { uri: document.uri, document, prefix: `${file}: `, top: true };
}

function toDiagnostics(document, cwd, parsed) {
    const byUri = new Map();
    for (const item of parsed) {
        const place = placeOf(document, cwd, item.file);
        const range = place.top
            ? rangeAt(document, 1, 1)
            : rangeAt(place.document, item.line, item.column);
        const where = place.top ? `${place.prefix}${item.line}:${item.column}: ` : '';
        const diagnostic = new vscode.Diagnostic(range, where + item.message, SEVERITY[item.severity]);
        diagnostic.source = 'tslang';
        // shown as tslang(N) in the Problems panel, beside the ts(N) of VS Code's own checker
        if (item.code !== null && item.code !== undefined) {
            diagnostic.code = item.code;
        }
        if (item.notes.length > 0) {
            diagnostic.relatedInformation = item.notes.map((note) => {
                const notePlace = placeOf(document, cwd, note.file);
                return new vscode.DiagnosticRelatedInformation(
                    new vscode.Location(notePlace.uri, rangeAt(notePlace.document, note.line, note.column)),
                    note.message
                );
            });
        }

        const key = place.uri.toString();
        if (!byUri.has(key)) {
            byUri.set(key, { uri: place.uri, list: [] });
        }

        byUri.get(key).list.push(diagnostic);
    }

    return byUri;
}

// diagnostics on a file are its own check's plus what checks of the files importing it found
function publish(target) {
    const key = target.toString();
    const own = runs.has(key) ? runs.get(key).own || [] : [];
    const others = elsewhere.has(key) ? [...elsewhere.get(key).values()].flat() : [];
    collection.set(target, [...own, ...others]);
}

function setResults(document, byUri) {
    const self = document.uri.toString();
    const run = runs.get(self);
    run.own = byUri.has(self) ? byUri.get(self).list : [];
    publish(document.uri);

    const touched = new Set();
    for (const [key, entry] of elsewhere) {
        if (entry.delete(self)) {
            touched.add(key);
        }
    }

    for (const [key, { uri, list }] of byUri) {
        if (key === self) {
            continue;
        }

        if (!elsewhere.has(key)) {
            elsewhere.set(key, new Map());
        }

        elsewhere.get(key).set(self, list);
        touched.add(key);
    }

    for (const key of touched) {
        if (elsewhere.has(key) && elsewhere.get(key).size === 0) {
            elsewhere.delete(key);
        }

        publish(vscode.Uri.parse(key));
    }
}

function stop(run) {
    if (run.timer) {
        clearTimeout(run.timer);
        run.timer = undefined;
    }

    if (run.child) {
        run.child.kill();
        run.child = undefined;
    }
}

function check(document) {
    if (!wanted(document)) {
        return;
    }

    const key = document.uri.toString();
    if (!runs.has(key)) {
        runs.set(key, { generation: 0 });
    }

    const run = runs.get(key);
    stop(run);
    const generation = ++run.generation;

    const config = settings(document);
    const compiler = config.get('path', 'tslang') || 'tslang';
    const args = argumentsFor(document);
    const cwd = path.dirname(document.fileName);
    const env = { ...process.env, ...config.get('env', {}) };
    const started = Date.now();

    let child;
    try {
        child = childProcess.spawn(compiler, args, { cwd, env, windowsHide: true });
    } catch (error) {
        reportSpawnError(compiler, error);
        return;
    }

    run.child = child;
    let text = '';
    child.stdout.on('data', (chunk) => (text += chunk));
    child.stderr.on('data', (chunk) => (text += chunk));
    child.stdin.on('error', () => {}); // the compiler may stop before reading all of it

    const timeout = setTimeout(() => {
        if (run.generation === generation && run.child === child) {
            output.appendLine(`tslang: ${document.fileName}: no answer in ${config.get('timeout')} ms, stopped`);
            child.kill();
        }
    }, config.get('timeout', 30000));

    child.on('error', (error) => {
        clearTimeout(timeout);
        if (run.generation === generation) {
            run.child = undefined;
            reportSpawnError(compiler, error);
        }
    });

    child.on('close', (code, signal) => {
        clearTimeout(timeout);
        if (run.generation !== generation) {
            return; // a newer check replaced this one
        }

        run.child = undefined;
        if (signal || code === null) {
            return; // stopped: by a newer check, the timeout or closing the editor
        }

        output.appendLine(
            `${compiler} ${args.join(' ')}  [${path.basename(document.fileName)}] exit ${code}, ${Date.now() - started} ms`
        );

        const parsed = parseCheckOutput(text);
        if (code !== 0 && parsed.length === 0) {
            output.appendLine(text.trimEnd() || '(nothing printed)');
            parsed.push({
                file: null,
                line: 1,
                column: 1,
                severity: 'error',
                message: `tslang stopped with exit code ${code} and no message it could place; see Output > tslang`,
                notes: [],
            });
        }

        setResults(document, toDiagnostics(document, cwd, parsed));
    });

    child.stdin.end(document.getText());
}

function reportSpawnError(compiler, error) {
    output.appendLine(`tslang: can't run '${compiler}': ${error.message}`);
    if (!missingCompilerShown) {
        missingCompilerShown = true;
        vscode.window
            .showWarningMessage(
                `tslang: can't run '${compiler}' (${error.code || error.message}). Set "tslang.path" to the compiler.`,
                'Open Settings'
            )
            .then((choice) => {
                if (choice) {
                    vscode.commands.executeCommand('workbench.action.openSettings', 'tslang.path');
                }
            });
    }
}

function schedule(document, delay) {
    if (!wanted(document)) {
        return;
    }

    const key = document.uri.toString();
    if (!runs.has(key)) {
        runs.set(key, { generation: 0 });
    }

    const run = runs.get(key);
    if (run.timer) {
        clearTimeout(run.timer);
    }

    run.timer = setTimeout(() => {
        run.timer = undefined;
        check(document);
    }, delay);
}

function forget(document) {
    const key = document.uri.toString();
    const run = runs.get(key);
    if (!run) {
        return;
    }

    stop(run);
    run.generation++;
    setResults(document, new Map());
    runs.delete(key);
    publish(document.uri);
}

function checkAllOpen() {
    for (const document of vscode.workspace.textDocuments) {
        if (wanted(document)) {
            check(document);
        } else if (runs.has(document.uri.toString())) {
            forget(document);
        }
    }
}

function activate(context) {
    collection = vscode.languages.createDiagnosticCollection('tslang');
    output = vscode.window.createOutputChannel('tslang');
    context.subscriptions.push(collection, output);

    context.subscriptions.push(
        vscode.workspace.onDidOpenTextDocument((document) => check(document)),
        vscode.workspace.onDidSaveTextDocument((document) => {
            if (settings(document).get('checkOn', 'type') === 'save') {
                check(document);
            }
        }),
        vscode.workspace.onDidChangeTextDocument((event) => {
            const document = event.document;
            if (event.contentChanges.length > 0 && settings(document).get('checkOn', 'type') === 'type') {
                schedule(document, settings(document).get('delay', 500));
            }
        }),
        vscode.workspace.onDidCloseTextDocument((document) => forget(document)),
        vscode.workspace.onDidChangeConfiguration((event) => {
            if (event.affectsConfiguration('tslang')) {
                missingCompilerShown = false;
                checkAllOpen();
            }
        }),
        vscode.commands.registerCommand('tslang.check', () => {
            const editor = vscode.window.activeTextEditor;
            if (editor) {
                check(editor.document);
            }
        }),
        vscode.commands.registerCommand('tslang.showOutput', () => output.show(true))
    );

    checkAllOpen();
}

function deactivate() {
    for (const run of runs.values()) {
        stop(run);
    }
}

module.exports = { activate, deactivate };
