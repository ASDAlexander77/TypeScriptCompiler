# tslang in a Visual Studio C++ project

A build customization that compiles the `.ts` (and `.tsx`) files of a Visual Studio C++ project with tslang:

- **Compiling:** each file becomes an object (`tslang --emit=obj`), and the linker takes it in with the C++ objects.
- **Errors and warnings:** tslang's errors and warnings go to the Error List with their file, line and number, `tslang(N)`
  (see [diagnostic-codes.md](../../diagnostic-codes.md)). A double click opens the line.
- **Linking:** an executable or a DLL links tslang's runtime: the default library built for the memory model and the
  configuration, the async runtime, and gc's collector under `-mm=gc`.
- **Options:** every option is on the file's property page, **tslang (TypeScript)**.

## Add it to a project

1. Copy `tslang.props`, `tslang.targets` and `tslang.xml` somewhere (beside the project, say), then
   **Project > Build Dependencies > Build Customizations... > Find Existing...** and pick `tslang.targets`. Visual Studio adds the
   imports. Or add them to the `.vcxproj` by hand:
   ```xml
   <ImportGroup Label="ExtensionSettings">
     <Import Project="tslang\tslang.props" />
   </ImportGroup>
   ...
   <ImportGroup Label="ExtensionTargets">
     <Import Project="tslang\tslang.targets" />
   </ImportGroup>
   ```
2. Tell it where tslang is: the folder with `tslang.exe`, its runtime libraries and `defaultlib` (an installed release).
   Set the `TSLANG_DIR` environment variable, or put the folder in the project, or in a property sheet:
   ```xml
   <PropertyGroup>
     <TslangDir>C:\tslang</TslangDir>
   </PropertyGroup>
   ```
   Without it, `tslang.exe` is taken from `PATH`, and you link the runtime yourself.
3. Use the static CRT, as tslang's runtime does: **C/C++ > Code Generation > Runtime Library** `/MT` in Release, `/MTd`
   in Debug.
4. Add the `.ts` files. A file with the program's `main`, in a project with no C++ `main`, needs **Entry Point** = Yes
   (`--entry-point`).

```xml
<ItemGroup>
  <ClCompile Include="helper.cpp" />
  <TSLANG Include="hello.ts">
    <EntryPoint>true</EntryPoint>
  </TSLANG>
</ItemGroup>
```

`hello.ts` can call C functions of the project's C++ files (`declare function helper(x: number): number;` for
`extern "C" double helper(double)`).

## Project properties

| Property | Default | |
|---|---|---|
| `TslangDir` | `$(TSLANG_DIR)` | The folder with `tslang.exe`, its runtime libraries and `defaultlib` |
| `TslangExe` | `$(TslangDir)tslang.exe`, else `tslang.exe` | The compiler to run, if it is not the one in `TslangDir` |
| `TslangMemoryModel` | `gc` | The program's memory model (`gc`, `rc`, `own`, `none`): every `.ts` file is compiled with it, and the default library built for it is linked |
| `TslangLinkRuntime` | `true` | Link tslang's runtime into an executable or a DLL that has `.ts` files |

A configuration with the debug libraries (`UseDebugLibraries`, Debug) compiles with `--di --opt_level=0` and links the
debug default library; the other one with `--opt --opt_level=3` and the release library.

## The file's options

| Page | Options |
|---|---|
| General | Entry Point (`--entry-point`), tsconfig.json (`-p`), Default Library Path, No Default Library, Disable Warnings (`--nowarn`), Include Paths (`-I`) |
| Code Generation | Debug Information (`--di`, `--lldb`), Export Symbols (`--export`), Write Declarations (`--embed-declarations`), Target Triple (`--mtriple`), GPU Architectures (`--gpu-arch`) |
| Optimization | `--opt`, `--opt_level`, `--size_level`, `--fast-math`, `--fast-reductions` |
| Memory | Memory Model (`--mm`), `-mm=own` Fallback (`--own-fallback`), Atomic Reference Counts (`--atomic-rc`), No Stack Promotion |
| Language | Strict Null Checks, Check Reads (`--check-reads`), JSX (`--jsx`, `--jsx-factory`) |
| Advanced | Whole Program, No Alias Tags, No Loop Splitting, No String Append Builder, Static Initializers As A Method |
| Command Line | Additional Options: any other option of `tslang --help` |

tslang's messages are also kept in `$(IntDir)<file>.tslang.log`.
