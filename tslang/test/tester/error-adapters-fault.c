// Stands in the default library for a keys adapter of an Error class that has the ownership of what it returns wrong
// (CASE=heap-sees of error-adapters-defaultlib.cmake), so that the test is known to see one: it calls the library's, and
// changes the reference count of the text a key's value is. FAULT is -1 (released once too often) or 1 (retained once
// too often, a leak).

#include <string.h>

// both are given the names of the adapter and of the library's one by the test
void *the_library_adapter(void *box, double op, void *key, void *value);

// a value of type any: ANY_SIZE, ANY_TYPE and ANY_DATA of TypeScript/Defines.h
struct Any
{
    long long size;
    const char *type;
    char *text;
};

void *faulty_adapter(void *box, double op, void *key, void *value)
{
    struct Any *result = (struct Any *)the_library_adapter(box, op, key, value);
    // (ANY_KEYS_OP_GET)
    if (op == 0 && result && !strcmp(result->type, "string"))
    {
        // in front of a block: the text's length, and the count, -1 in a literal
        int *count = (int *)result->text - 1;
        if (*count > 1)
        {
            *count += FAULT;
        }
    }

    return result;
}
