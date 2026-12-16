import "./application";

// called from C++ by this name: @dllexport keeps it as it is written
@dllexport
export function Main()
{
    Application.run();
}
