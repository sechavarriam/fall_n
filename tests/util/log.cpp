// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// util::log filters messages by level, delivers them whole to an injectable sink, formats
// only the messages that pass, and serializes the deliveries of several threads.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <format>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "doctest.h"

#include <fall_n/util/log.hh>

namespace util = fall_n::util;

namespace {

// Number of times a Tally argument was formatted.
int tally_formats = 0;

// Argument whose formatting has a side effect: it counts itself in tally_formats.
struct Tally {};

// One delivered message, with its views copied.
struct Captured {
    util::Level level;
    std::string source;
    std::string text;
};

// Installs a sink that records every message; restores the default sink and level when it
// goes out of scope, so that the cases do not depend on each other.
class Capture {
public:
    Capture()
    {
        util::set_sink([this](const util::Message& m) {
            messages.push_back({m.level, std::string{m.source}, std::string{m.text}});
        });
    }
    ~Capture()
    {
        util::set_sink({});
        util::set_level(util::Level::warning);
    }
    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;

    std::vector<Captured> messages;
};

} // namespace

template <>
struct std::formatter<Tally> : std::formatter<int> {
    auto format(Tally, std::format_context& ctx) const
    {
        ++tally_formats;
        return std::formatter<int>::format(tally_formats, ctx);
    }
};

TEST_CASE("the default level is warning")
{
    CHECK(util::level() == util::Level::warning);
    CHECK_FALSE(util::enabled(util::Level::debug));
    CHECK_FALSE(util::enabled(util::Level::info));
    CHECK(util::enabled(util::Level::warning));
    CHECK(util::enabled(util::Level::error));
    CHECK_FALSE(util::enabled(util::Level::off));
}

TEST_CASE("a sink receives the level, source and text of the messages that pass")
{
    Capture capture;

    util::debug("test::source", "dropped {}", 1);
    util::info("test::source", "dropped {}", 2);
    util::warning("test::source", "x = {}", 3);
    util::error("test::other", "y = {:.2f}", 0.5);
    util::log(util::Level::warning, "test::plain", "plain text");

    REQUIRE(capture.messages.size() == 3);
    CHECK(capture.messages[0].level == util::Level::warning);
    CHECK(capture.messages[0].source == "test::source");
    CHECK(capture.messages[0].text == "x = 3");
    CHECK(capture.messages[1].level == util::Level::error);
    CHECK(capture.messages[1].source == "test::other");
    CHECK(capture.messages[1].text == "y = 0.50");
    CHECK(capture.messages[2].level == util::Level::warning);
    CHECK(capture.messages[2].source == "test::plain");
    CHECK(capture.messages[2].text == "plain text");

    util::set_level(util::Level::debug);
    util::debug("test::source", "trace {}", 4);
    util::info("test::source", "progress {}", 5);
    REQUIRE(capture.messages.size() == 5);
    CHECK(capture.messages[3].level == util::Level::debug);
    CHECK(capture.messages[3].text == "trace 4");
    CHECK(capture.messages[4].level == util::Level::info);
    CHECK(capture.messages[4].text == "progress 5");
}

TEST_CASE("set_level(off) silences every message")
{
    Capture capture;
    util::set_level(util::Level::off);

    CHECK(util::level() == util::Level::off);
    CHECK_FALSE(util::enabled(util::Level::error));
    util::debug("test", "a");
    util::info("test", "b");
    util::warning("test", "c");
    util::error("test", "d");
    util::log(util::Level::error, "test", "e");
    CHECK(capture.messages.empty());

    // A message never carries Level::off, so it does not pass even at the lowest level.
    util::set_level(util::Level::debug);
    util::log(util::Level::off, "test", "f");
    CHECK(capture.messages.empty());
}

TEST_CASE("the floor drops what the level lets through")
{
    Capture capture;
    util::set_level(util::Level::debug);
    CHECK(util::floor() == util::Level::debug);
    util::set_floor(util::Level::warning);

    CHECK_FALSE(util::enabled(util::Level::info));
    util::info("test", "a");
    util::warning("test", "b");
    util::set_level(util::Level::error); // the higher of the two rules
    util::warning("test", "c");

    util::set_floor(util::Level::debug);
    util::set_level(util::Level::info);
    util::info("test", "d");
    REQUIRE(capture.messages.size() == 2);
    CHECK(capture.messages[0].text == "b");
    CHECK(capture.messages[1].text == "d");
}

TEST_CASE("the arguments are formatted only when the level passes")
{
    Capture capture;
    tally_formats = 0;

    util::debug("test", "{}", Tally{});
    util::info("test", "{}", Tally{});
    CHECK(tally_formats == 0);
    CHECK(capture.messages.empty());

    util::warning("test", "{}", Tally{});
    CHECK(tally_formats == 1);
    REQUIRE(capture.messages.size() == 1);
    CHECK(capture.messages[0].text == "1");

    util::set_level(util::Level::off);
    util::error("test", "{}", Tally{});
    CHECK(tally_formats == 1);
}

TEST_CASE("an empty sink restores the default one, which writes to std::cerr")
{
    std::ostringstream err;
    auto* const saved = std::cerr.rdbuf(err.rdbuf());
    {
        Capture capture;
        util::warning("test::sink", "to the capture");
        CHECK(capture.messages.size() == 1);
    }
    util::warning("test::sink", "to cerr {}", 7);
    util::info("test::sink", "below the level");
    std::cerr.rdbuf(saved);

    CHECK(err.str() == "fall_n warning [test::sink]: to cerr 7\n");
}

TEST_CASE("messages from several threads all arrive whole")
{
    constexpr int num_threads = 8;
    constexpr int per_thread = 500;

    Capture capture;
    util::set_level(util::Level::info);

    // The sink of Capture is not synchronized itself, so a lost or torn message would show
    // as a wrong count or text below; this counter also catches overlapping calls.
    std::atomic<int> inside{0};
    std::atomic<int> overlaps{0};
    util::set_sink([&](const util::Message& m) {
        if (inside.fetch_add(1) != 0) {
            ++overlaps;
        }
        capture.messages.push_back({m.level, std::string{m.source}, std::string{m.text}});
        inside.fetch_sub(1);
    });

    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([t] {
            for (int i = 0; i < per_thread; ++i) {
                util::info("test::thread", "thread {} message {}", t, i);
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    CHECK(overlaps.load() == 0);
    REQUIRE(capture.messages.size() == static_cast<std::size_t>(num_threads * per_thread));

    std::vector<int> seen(static_cast<std::size_t>(num_threads * per_thread), 0);
    for (const auto& m : capture.messages) {
        CHECK(m.level == util::Level::info);
        CHECK(m.source == "test::thread");
        int t = -1;
        int i = -1;
        std::istringstream in{m.text};
        std::string w1;
        std::string w2;
        in >> w1 >> t >> w2 >> i;
        REQUIRE(w1 == "thread");
        REQUIRE(w2 == "message");
        REQUIRE((t >= 0 && t < num_threads && i >= 0 && i < per_thread));
        CHECK(m.text == std::format("thread {} message {}", t, i));
        ++seen[static_cast<std::size_t>(t * per_thread + i)];
    }
    CHECK(std::ranges::all_of(seen, [](int n) { return n == 1; }));
}
