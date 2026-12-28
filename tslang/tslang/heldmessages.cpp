#include "heldmessages.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cassert>
#include <utility>

HeldMessages::HeldMessages() : llvm::raw_ostream(/*unbuffered=*/true), errsHasColors(llvm::errs().has_colors())
{
    enable_colors(llvm::errs().colors_enabled());
}

void HeldMessages::addColorChange(ColorChange::Kind kind, Colors color, bool bold, bool background)
{
    if (colors_enabled())
    {
        colorChanges.push_back({text.size(), kind, color, bold, background});
    }
}

llvm::raw_ostream &HeldMessages::changeColor(enum Colors color, bool bold, bool background)
{
    addColorChange(ColorChange::Change, color, bold, background);
    return *this;
}

llvm::raw_ostream &HeldMessages::resetColor()
{
    addColorChange(ColorChange::Reset);
    return *this;
}

llvm::raw_ostream &HeldMessages::reverseColor()
{
    addColorChange(ColorChange::Reverse);
    return *this;
}

std::string HeldMessages::take()
{
    std::string taken;
    size_t written = 0;
    for (auto &change : colorChanges)
    {
        taken.append(text, written, change.offset - written);
        written = change.offset;
        switch (change.kind)
        {
        case ColorChange::Change:
            // as LLVM writes them to a terminal that takes ANSI codes
            if (change.color == Colors::SAVEDCOLOR)
            {
                taken += "\033[1m";
            }
            else
            {
                auto code = static_cast<int>(change.color);
                auto base = (change.background ? 40 : 30) + (code >= 8 ? 60 : 0);
                taken += change.bold ? "\033[0;1;" : "\033[0;";
                taken += std::to_string(base + code % 8) + "m";
            }

            break;
        case ColorChange::Reset:
            taken += "\033[0m";
            break;
        case ColorChange::Reverse:
            taken += "\033[7m";
            break;
        }
    }

    taken.append(text, written);
    text.clear();
    colorChanges.clear();
    return taken;
}

void HeldMessages::printTo(llvm::raw_ostream &os)
{
    llvm::StringRef held(text);
    size_t written = 0;
    for (auto &change : colorChanges)
    {
        os << held.slice(written, change.offset);
        written = change.offset;
        switch (change.kind)
        {
        case ColorChange::Change:
            os.changeColor(change.color, change.bold, change.background);
            break;
        case ColorChange::Reset:
            os.resetColor();
            break;
        case ColorChange::Reverse:
            os.reverseColor();
            break;
        }
    }

    os << held.substr(written);
    text.clear();
    colorChanges.clear();
}

OrderedMessages::OrderedMessages(size_t count, std::recursive_mutex &mutex)
    : modules(count), mutex(mutex), failed(count)
{
}

HeldMessages &OrderedMessages::stream(size_t index)
{
    return modules[index].messages;
}

void OrderedMessages::finished(size_t index, int error)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto &module = modules[index];
    assert(!module.finished && "a module is finished once");
    module.finished = true;
    // (were it twice anyway: a failure is not taken back)
    if (!module.error)
    {
        module.error = error;
    }

    if (module.error && index < failed)
    {
        failed = index;
    }

    while (next < modules.size() && next <= failed && modules[next].finished)
    {
        modules[next++].messages.printTo(llvm::errs());
    }
}

bool OrderedMessages::wanted(size_t index) const
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return index <= failed;
}

int OrderedMessages::error() const
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return failed < modules.size() ? modules[failed].error : 0;
}

int OrderedMessages::endAt(size_t index)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto isLater = failed < index && failed < modules.size();
    for (auto end = isLater ? failed + 1 : (std::min)(index, modules.size()); next < end; next++)
    {
        if (modules[next].finished)
        {
            modules[next].messages.printTo(llvm::errs());
        }
    }

    return isLater ? modules[failed].error : 0;
}
