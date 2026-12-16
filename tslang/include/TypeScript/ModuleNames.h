#ifndef TYPESCRIPT_MODULENAMES_H_
#define TYPESCRIPT_MODULENAMES_H_

#include <cstring>
#include <string>
#include <string_view>

namespace typescript
{

// What a module declares is in a namespace of its own, `m1_<hash of its path>` (MLIRGenImpl::moduleNamespaceName, #1577):
// its class `K` is `m1_12047987844917453248.K` in the program. Shown to the user a name is the one written, so this
// takes the module's part out of a text: an identifier that ends in `_` and 12 digits or more, and the `.` after it.
// No LLVM in it: the runtime and compiled programs use it too.
// In place, and returns the length left: the report of an uncaught exception allocates nothing.
inline size_t removeModuleNames(char *text, size_t length)
{
    auto isDigit = [](char c) { return c >= '0' && c <= '9'; };
    auto isNamePart = [&](char c) { return isDigit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };

    size_t used = 0;
    for (size_t index = 0; index < length;)
    {
        if (!isNamePart(text[index]))
        {
            text[used++] = text[index++];
            continue;
        }

        auto end = index;
        while (end < length && isNamePart(text[end]))
        {
            end++;
        }

        auto digits = end;
        while (digits > index && isDigit(text[digits - 1]))
        {
            digits--;
        }

        auto isModule = end - digits >= 12 && digits > index && text[digits - 1] == '_' && end + 1 < length &&
                        text[end] == '.' && (isNamePart(text[end + 1]) || text[end + 1] == '.');
        if (isModule)
        {
            index = end + 1;
            continue;
        }

        while (index < end)
        {
            text[used++] = text[index++];
        }
    }

    return used;
}

inline void removeModuleNames(char *text)
{
    text[removeModuleNames(text, std::strlen(text))] = 0;
}

inline std::string withoutModuleNames(std::string_view text)
{
    std::string result(text);
    result.resize(removeModuleNames(result.data(), result.size()));
    return result;
}

} // namespace typescript

#endif // TYPESCRIPT_MODULENAMES_H_
