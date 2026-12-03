# JSX options (MLIRGenJsx.cpp, docs/jsx.md): the factory and the fragment's tag named by --jsx-factory /
# --jsx-fragment-factory and by "jsxFactory" / "jsxFragmentFactory" in tsconfig.json, a file's
# `/** @jsx */` comment winning over both, a .ts file importing a .tsx one, and the errors: no factory
# declared, the automatic runtime. The JIT runs use --no-default-lib, so no default library is needed.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}/project")

# run(<dir> <tslang arguments...>): out, err and status in the caller
macro(run dir)
    execute_process(COMMAND "${TSLANG}" ${ARGN}
        WORKING_DIRECTORY "${dir}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE status)
endmacro()

# check(<expected stdout> <dir> <tslang arguments...>)
function(check expected dir)
    run("${dir}" ${ARGN})
    if(NOT status EQUAL 0 OR NOT out STREQUAL "${expected}")
        message(FATAL_ERROR "tslang ${ARGN} (in ${dir}): exit ${status}\nexpected: ${expected}\n     got: ${out}\n${err}")
    endif()
endfunction()

# fails(<text the error must hold> <dir> <tslang arguments...>)
function(fails expected dir)
    run("${dir}" ${ARGN})
    if(status EQUAL 0)
        message(FATAL_ERROR "tslang ${ARGN} (in ${dir}) succeeded; expected an error with: ${expected}\n${out}")
    endif()
    string(FIND "${err}" "${expected}" at)
    if(at EQUAL -1)
        message(FATAL_ERROR "tslang ${ARGN} (in ${dir}): the error does not say '${expected}':\n${err}")
    endif()
endfunction()

# a file with no `@jsx` comment: `h` and `Group` are the factory and the fragment's tag only when named so
set(factory [=[
function h(tag: string, props: { id: string } | null, ...children: string[]): string {
    let s = "<" + tag + (props != null ? " id=" + props.id : "") + ">";
    for (const c of children) {
        s += c;
    }

    return s + "</" + tag + ">";
}

const Group = "group";
]=])

file(WRITE "${WORK_DIR}/plain.tsx" "${factory}" [=[
function main() {
    print(<p id="a">x</p>);
    print(<>y</>);
}
]=])

set(expected "<p id=a>x</p>\n<group>y</group>")

# --- the command line --------------------------------------------------------------------------
check("${expected}" "${WORK_DIR}" --emit=jit --no-default-lib --jsx-factory=h --jsx-fragment-factory=Group plain.tsx)
# "react", "preserve" and "react-native" are all the classic factory call
check("${expected}" "${WORK_DIR}" --emit=jit --no-default-lib --jsx=preserve --jsx-factory=h --jsx-fragment-factory=Group plain.tsx)

# --- tsconfig.json: compilerOptions, as tsc reads them -----------------------------------------
file(WRITE "${WORK_DIR}/project/tsconfig.json" [=[
{
    "compilerOptions": { "jsx": "react", "jsxFactory": "h", "jsxFragmentFactory": "Group" },
    "files": ["../plain.tsx"],
    "tslang": { "no-default-lib": true }
}
]=])
check("${expected}" "${WORK_DIR}" --emit=jit -p project)

# --- a file's comment wins over the options ----------------------------------------------------
file(WRITE "${WORK_DIR}/pragma.tsx" [=[
/** @jsx tag */
/** @jsxFrag Bare */
]=] "${factory}" [=[
function tag(name: string, props: { id: string } | null, ...children: string[]): string {
    let s = name + ":";
    for (const c of children) {
        s += c;
    }

    return s;
}

const Bare = "bare";

function main() {
    print(<p id="a">x</p>);
    print(<>y</>);
}
]=])
check("p:x\nbare:y" "${WORK_DIR}" --emit=jit --no-default-lib --jsx-factory=h --jsx-fragment-factory=Group pragma.tsx)

# --- a .ts file importing a .tsx one: compiled on its own (the JIT cache) and as one module -------
file(WRITE "${WORK_DIR}/view.tsx" [=[
/** @jsx h */
function h(tag: string, props: null, ...children: string[]): string {
    let s = "";
    for (const c of children) {
        s += c;
    }

    return "<" + tag + ">" + s + "</" + tag + ">";
}

export function view(name: string): string {
    return <section><h1>{name}</h1></section>;
}
]=])
file(WRITE "${WORK_DIR}/app.ts" [=[
import { view } from "./view";

function main() {
    print(view("home"));
}
]=])
check("<section><h1>home</h1></section>" "${WORK_DIR}" --emit=jit --no-default-lib app.ts)
check("<section><h1>home</h1></section>" "${WORK_DIR}" --emit=jit --no-default-lib --jit-cache=false app.ts)

# --- nothing named: the factory is `h` and the fragment's tag `Fragment`, here the program's own -------
file(WRITE "${WORK_DIR}/default.tsx" "${factory}" [=[
const Fragment = "frag";

function main() {
    print(<p id="a">x</p>);
    print(<>y</>);
}
]=])
check("<p id=a>x</p>\n<frag>y</frag>" "${WORK_DIR}" --emit=jit --no-default-lib default.tsx)

# --- the errors ----------------------------------------------------------------------------------
# a factory named and not declared; `h` too, with the default library (which has one) left out: one error,
# and no "failed statement" after it
file(WRITE "${WORK_DIR}/bare.tsx" [=[
const e = <div />;
]=])
fails("the JSX factory 'React' can't be found" "${WORK_DIR}" --emit=jit --no-default-lib --jsx-factory=React.createElement plain.tsx)
fails("the JSX factory 'h' can't be found" "${WORK_DIR}" --emit=jit --no-default-lib bare.tsx)
string(FIND "${err}" "failed statement" at)
if(NOT at EQUAL -1)
    message(FATAL_ERROR "a \"failed statement\" error after the factory's:\n${err}")
endif()
fails("the automatic JSX runtime" "${WORK_DIR}" --emit=jit --no-default-lib --jsx=react-jsx --jsx-factory=h plain.tsx)
fails("the JSX factory 'h.' is not a name or a dotted name" "${WORK_DIR}" --emit=jit --no-default-lib --jsx-factory=h. plain.tsx)
