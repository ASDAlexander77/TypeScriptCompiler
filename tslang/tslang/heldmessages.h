#ifndef TSLANG_HELDMESSAGES_H_
#define TSLANG_HELDMESSAGES_H_

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

// A module's messages, held until they can be printed. Colours are held as the calls made (changeColor and the like),
// not as bytes: a Windows console takes its colour from a call, made while the text is written, not from the text.
class HeldMessages : public llvm::raw_ostream
{
public:
    HeldMessages();

    // what llvm::errs() says, so that what is held for a terminal is coloured
    bool has_colors() const override { return errsHasColors; }

    llvm::raw_ostream &changeColor(enum Colors color, bool bold = false, bool background = false) override;
    llvm::raw_ostream &resetColor() override;
    llvm::raw_ostream &reverseColor() override;

    // the text held, without its colours
    llvm::StringRef held() const { return text; }

    // the text held, its colours as ANSI codes; nothing is held afterwards
    std::string take();

    // writes what is held to `os`, changing its colours where they were changed; nothing is held afterwards
    void printTo(llvm::raw_ostream &os);

private:
    struct ColorChange
    {
        enum Kind
        {
            Change,
            Reset,
            Reverse
        };

        size_t offset;
        Kind kind;
        Colors color;
        bool bold;
        bool background;
    };

    void write_impl(const char *ptr, size_t size) override { text.append(ptr, size); }
    uint64_t current_pos() const override { return text.size(); }
    void addColorChange(ColorChange::Kind kind, Colors color = Colors::SAVEDCOLOR, bool bold = false,
                        bool background = false);

    std::string text;
    std::vector<ColorChange> colorChanges;
    bool errsHasColors;
};

// One stream for each of `count` modules, printed to stderr in order as soon as every earlier one is finished: what is
// printed does not depend on the order the modules finish in. After the first module (in order) that failed, nothing
// of a later one is printed.
//
// Each module that is wanted() has to be finished(), once: a module's messages wait for every earlier one, so one
// left unfinished keeps those of a later module that failed from ever being printed. One no longer wanted need not be
// started. error() is final only once every wanted module is finished: until then an earlier one may still fail.
//
// The lock is the caller's, for what else it guards, or prints, in step with these messages. It is recursive: an error
// that ends the process may come while its thread holds it (endAt).
class OrderedMessages
{
public:
    OrderedMessages(size_t count, std::recursive_mutex &mutex);

    // the module's stream; written by one thread, and not after finished(index)
    HeldMessages &stream(size_t index);
    // safe from any thread
    void finished(size_t index, int error);
    // false once an earlier module failed
    bool wanted(size_t index) const;
    // the first failed module's, in order; 0 if none
    int error() const;

    // For an error that ends the process in the middle of module `index` (past the last: of none of them). Prints what
    // the modules before it said, but for those not finished, up to the first that failed. That one's error, which then
    // is the build's; 0 if none failed
    int endAt(size_t index);

private:
    struct Module
    {
        HeldMessages messages;
        bool finished = false;
        int error = 0;
    };

    std::vector<Module> modules;
    std::recursive_mutex &mutex;
    // the first module not printed yet, and the first (in order) of those that failed: modules.size() while none did
    size_t next = 0;
    size_t failed;
};

#endif // TSLANG_HELDMESSAGES_H_
