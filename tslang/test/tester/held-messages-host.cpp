// The checks of HeldMessages and OrderedMessages (tslang/heldmessages.h) - see held-messages.cmake, which compares
// what is printed to stderr with what has to be. What fails here is said on stdout, and is the exit code.
#include "heldmessages.h"

#include "llvm/Support/WithColor.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static int failures = 0;
static std::recursive_mutex printing;
#define CHECK(condition)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(condition))                                                                                              \
        {                                                                                                              \
            printf("line %d: %s\n", __LINE__, #condition);                                                             \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

// keeps the text written and, in its place among it, each call that changes a colour
class Recorder : public llvm::raw_ostream
{
public:
    std::string record;

    Recorder() : llvm::raw_ostream(/*unbuffered=*/true)
    {
    }

    llvm::raw_ostream &changeColor(enum Colors color, bool bold, bool background) override
    {
        record += "<" + std::to_string(static_cast<int>(color)) + (bold ? " bold" : "") + (background ? " bg" : "") + ">";
        return *this;
    }

    llvm::raw_ostream &resetColor() override
    {
        record += "<reset>";
        return *this;
    }

    llvm::raw_ostream &reverseColor() override
    {
        record += "<reverse>";
        return *this;
    }

private:
    void write_impl(const char *ptr, size_t size) override
    {
        record.append(ptr, size);
    }

    uint64_t current_pos() const override
    {
        return record.size();
    }
};

static void say(llvm::raw_ostream &os)
{
    llvm::WithColor::error(os, "tslang") << "bad\n";
    llvm::WithColor::warning(os, "tslang") << "careful\n";
    os.changeColor(llvm::raw_ostream::GREEN, false, true) << "green ";
    os.reverseColor() << "reverse";
    os.resetColor() << "\n";
}

// every order five modules can finish in, two of which fail: what the first of those and the ones before it said is
// printed, and nothing else
static void everyOrder()
{
    const int codes[] = {0, 7, 0, 9, 0};
    std::vector<int> order{0, 1, 2, 3, 4};
    do
    {
        OrderedMessages messages(5, printing);
        CHECK(messages.error() == 0 && messages.wanted(4));
        for (int i = 0; i < 5; i++)
        {
            messages.stream(i) << "m" << i << ";";
        }

        bool done[5] = {};
        for (auto i : order)
        {
            std::thread([&] { messages.finished(i, codes[i]); }).join();
            done[i] = true;
            int failed = done[1] ? 1 : done[3] ? 3 : 5;
            for (int k = 0; k < 5; k++)
            {
                CHECK(messages.wanted(k) == (k <= failed));
            }

            CHECK(messages.error() == (failed < 5 ? codes[failed] : 0));
        }

        llvm::errs() << "\n";
    } while (std::next_permutation(order.begin(), order.end()));
}

// a module that is no longer wanted is not started, and so never finished
static void unfinished()
{
    OrderedMessages messages(3, printing);
    messages.stream(0) << "a;";
    messages.stream(1) << "b;";
    messages.finished(1, 4);
    messages.finished(0, 0);
    CHECK(messages.error() == 4);
    llvm::errs() << "\n";
}

// each is printed as soon as every earlier one is finished, not at the end: said between the calls
static void asSoonAsCan()
{
    OrderedMessages messages(4, printing);
    for (int i = 0; i < 4; i++)
    {
        messages.stream(i) << "m" << i << ";";
    }

    for (auto i : {2, 0, 1, 3})
    {
        messages.finished(i, 0);
        llvm::errs() << "<" << i << ">";
    }

    llvm::errs() << "\n";
}

// finished twice, which a Debug build stops at: the failure is not taken back
static void finishedTwice()
{
#ifdef NDEBUG
    OrderedMessages messages(1, printing);
    messages.finished(0, 5);
    messages.finished(0, 0);
    CHECK(messages.error() == 5 && messages.wanted(0));
#endif
}

// an error that ends the process in the middle of a module: what those before it said, but for one not finished, and the
// first of them that failed, with its error
static void endsInTheMiddle()
{
    auto end = [](std::vector<std::pair<int, int>> finished, size_t index) {
        OrderedMessages messages(5, printing);
        for (int i = 0; i < 5; i++)
        {
            messages.stream(i) << "m" << i << ";";
        }

        for (auto [i, error] : finished)
        {
            messages.finished(i, error);
        }

        // (its thread may have the lock)
        std::lock_guard<std::recursive_mutex> lock(printing);
        llvm::errs() << "<";
        auto error = messages.endAt(index);
        llvm::errs() << ">\n";
        return error;
    };
    CHECK(end({{0, 0}, {2, 0}}, 3) == 0);
    CHECK(end({{0, 0}, {2, 6}}, 3) == 6);
    CHECK(end({{2, 6}, {1, 7}}, 4) == 7);
    // a later one's failure is not before it
    CHECK(end({{1, 0}, {3, 6}}, 2) == 0);
    // of no module
    CHECK(end({{1, 0}, {4, 0}}, SIZE_MAX) == 0);
    CHECK(end({{4, 6}}, SIZE_MAX) == 6);
    CHECK(end({}, 0) == 0);
}

static void allAtOnce()
{
    for (int round = 0; round < 300; round++)
    {
        OrderedMessages messages(16, printing);
        std::vector<std::thread> threads;
        for (int i = 0; i < 16; i++)
        {
            threads.emplace_back([&messages, i] {
                messages.stream(i) << i << ";";
                messages.finished(i, i == 12 || i == 14 ? i : 0);
            });
        }

        for (auto &thread : threads)
        {
            thread.join();
        }

        CHECK(messages.error() == 12);
        llvm::errs() << "\n";
    }
}

static void colors()
{
    CHECK(HeldMessages().has_colors() == llvm::errs().has_colors());

    // (stderr is a pipe under ctest)
    llvm::WithColor::setAutoDetectFunction([](const llvm::raw_ostream &) { return true; });

    Recorder direct;
    say(direct);
    CHECK(direct.record.find("<reset>") != std::string::npos);

    HeldMessages held;
    say(held);
    Recorder printed;
    held.printTo(printed);
    CHECK(printed.record == direct.record);
    CHECK(held.take().empty());

    say(held);
    CHECK(held.take() == "tslang: \033[0;1;31merror: \033[0mbad\ntslang: \033[0;1;35mwarning: \033[0mcareful\n"
                         "\033[0;42mgreen \033[7mreverse\033[0m\n");
    CHECK(held.take().empty());
}

int main()
{
    everyOrder();
    unfinished();
    asSoonAsCan();
    finishedTwice();
    endsInTheMiddle();
    allAtOnce();
    colors();
    return failures;
}
