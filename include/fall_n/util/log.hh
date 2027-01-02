// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The message log of fall_n: `util::Level`, `util::Message`, `util::Sink` and the functions
/// that filter and deliver messages. The library reports its diagnostics through `util::log`
/// and does not write to the standard streams itself. A program chooses the lowest level
/// that passes with `set_level` and the destination with `set_sink`. By default warnings
/// and errors go to std::cerr and the rest is dropped.
/// \code
/// util::set_level(util::Level::info);  // also progress and summaries
/// util::set_sink([](const util::Message& m) {
///     my_log << util::to_string(m.level) << ' ' << m.source << ": " << m.text << '\n';
/// });
/// util::info("example", "step {} converged in {} iterations", step, iterations);
/// \endcode

#include <array>
#include <atomic>
#include <format>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include <fall_n/util/Label.hh>

namespace fall_n::util {

/// Severity of a log message, from the least to the most severe.
///
/// `debug` is for solver traces, `info` for progress and summaries, `warning` for problems
/// that the library recovers from and `error` for failures. `off` is a threshold only:
/// passed to `set_level` it silences every message, and no message carries it.
enum class Level { debug, info, warning, error, off };

/// Label table of `Level`, which `to_string` and `from_string` read.
///
/// \return One row per level, in value order.
[[nodiscard]] constexpr std::array<Label<Level>, 5> labels(Level) noexcept
{
    return {{{Level::debug, "debug"},
             {Level::info, "info"},
             {Level::warning, "warning"},
             {Level::error, "error"},
             {Level::off, "off"}}};
}

static_assert(is_complete(labels(Level{})));

/// A message as a sink receives it.
///
/// The views refer to storage of the caller of the sink and are valid during the call only,
/// so a sink that keeps a message copies its text.
struct Message {
    Level level;             ///< Severity of the message, never `Level::off`.
    std::string_view source; ///< Component that emits it, such as "fe2::ContinuumLocal".
    std::string_view text;   ///< Text of the message, without a trailing newline.
};

/// Destination of the messages that pass the level, called once per message.
///
/// The log serializes the calls, so two calls never overlap, even when the messages come
/// from several threads. A sink runs under the lock of the log: it must not call `log`,
/// the formatting functions or `set_sink`, which would wait for that lock forever. An
/// exception thrown by the sink propagates to the code that emitted the message.
using Sink = std::function<void(const Message&)>;

namespace detail {

/// Shared state of the log: the level, the sink and the lock that serializes deliveries.
struct LogState {
    std::atomic<Level> level{Level::warning}; ///< Lowest level that passes.
    std::atomic<Level> floor{Level::debug};   ///< Level below which nothing passes.
    std::mutex mutex;                         ///< Serializes the sink calls and `set_sink`.
    Sink sink;                                ///< Sink of the program; empty for the default.
};

/// The one log state of the program.
///
/// A function-local static, so that every translation unit sees the same object and the
/// state is built at the first use.
///
/// \return The state, valid until the program ends.
/// \note Thread-safe: the language initializes the static once.
inline LogState& log_state() noexcept
{
    static LogState state;
    return state;
}

/// Default sink: writes "fall_n <level> [<source>]: <text>" and a newline to std::cerr.
///
/// \param message Message to write.
/// \note Not synchronized itself; `log` calls it under the lock of the log.
inline void write_cerr(const Message& message)
{
    std::cerr << std::format("fall_n {} [{}]: {}\n", to_string(message.level), message.source,
                             message.text);
}

} // namespace detail

/// Sets the lowest level that passes. `Level::off` silences every message.
///
/// \param threshold Lowest level that reaches the sink.
/// \note Thread-safe: the level is atomic. A message being formatted on another thread
///       while the level changes is checked against the old or the new level.
inline void set_level(Level threshold) noexcept
{
    detail::log_state().level.store(threshold, std::memory_order_relaxed);
}

/// Lowest level that passes, `Level::warning` until `set_level` changes it.
///
/// \return The current threshold.
/// \note Thread-safe: the level is atomic.
[[nodiscard]] inline Level level() noexcept
{
    return detail::log_state().level.load(std::memory_order_relaxed);
}

/// Drops the messages below a level, whatever `set_level` asks for.
///
/// The process of a parallel program that repeats the work of another one raises the floor, so
/// that a program sets the same level on all of them and reads each message once.
/// `petsc::Session` sets it to `Level::warning` on every rank but the first.
///
/// \param threshold Lowest level that passes with any `set_level`; `Level::debug` drops nothing.
/// \note Thread-safe: the floor is atomic.
inline void set_floor(Level threshold) noexcept
{
    detail::log_state().floor.store(threshold, std::memory_order_relaxed);
}

/// Level below which nothing passes, `Level::debug` until `set_floor` changes it.
///
/// \return The current floor.
/// \note Thread-safe: the floor is atomic.
[[nodiscard]] inline Level floor() noexcept
{
    return detail::log_state().floor.load(std::memory_order_relaxed);
}

/// Tells whether a message of a given level reaches the sink.
///
/// Code that builds an expensive message checks it first; the formatting functions
/// `debug`, `info`, `warning` and `error` check it themselves.
///
/// \param severity Level of the message.
/// \return `true` when `severity` is not `Level::off` and not below `level()` nor `floor()`.
/// \note Thread-safe: it reads atomic levels only.
[[nodiscard]] inline bool enabled(Level severity) noexcept
{
    return severity != Level::off && severity >= level() && severity >= floor();
}

/// Replaces the sink. An empty sink restores the default one, which writes to std::cerr.
///
/// \param sink The new destination of the messages, or an empty function.
/// \note Thread-safe: it takes the lock of the log, so it waits for a delivery in progress
///       and the next message goes to the new sink. It must not be called from a sink.
inline void set_sink(Sink sink)
{
    auto& state = detail::log_state();
    const std::scoped_lock lock{state.mutex};
    state.sink = std::move(sink);
}

/// Delivers a message to the sink when its level passes.
///
/// \param severity Level of the message. `Level::off` never passes.
/// \param source   Component that emits it, such as "fe2::ContinuumLocal".
/// \param text     Text of the message, without a trailing newline.
/// \note Thread-safe: the sink calls are serialized by the lock of the log, so messages
///       from several threads, OpenMP threads included, arrive whole and one at a time.
inline void log(Level severity, std::string_view source, std::string text)
{
    if (!enabled(severity)) {
        return;
    }
    auto& state = detail::log_state();
    const Message message{severity, source, text};
    const std::scoped_lock lock{state.mutex};
    if (state.sink) {
        state.sink(message);
    } else {
        detail::write_cerr(message);
    }
}

/// Formats and logs a message at `Level::debug`, for solver traces.
///
/// The arguments are formatted only when `enabled(Level::debug)` holds.
///
/// \param source Component that emits the message.
/// \param fmt    Format string of `std::format`, checked at compile time.
/// \param args   Values to format.
/// \note Thread-safe, as `log`.
template <class... Args>
void debug(std::string_view source, std::format_string<Args...> fmt, Args&&... args)
{
    if (enabled(Level::debug)) {
        log(Level::debug, source, std::format(fmt, std::forward<Args>(args)...));
    }
}

/// Formats and logs a message at `Level::info`, for progress and summaries.
///
/// The arguments are formatted only when `enabled(Level::info)` holds.
///
/// \param source Component that emits the message.
/// \param fmt    Format string of `std::format`, checked at compile time.
/// \param args   Values to format.
/// \note Thread-safe, as `log`.
template <class... Args>
void info(std::string_view source, std::format_string<Args...> fmt, Args&&... args)
{
    if (enabled(Level::info)) {
        log(Level::info, source, std::format(fmt, std::forward<Args>(args)...));
    }
}

/// Formats and logs a message at `Level::warning`, for problems that the library recovers
/// from.
///
/// The arguments are formatted only when `enabled(Level::warning)` holds.
///
/// \param source Component that emits the message.
/// \param fmt    Format string of `std::format`, checked at compile time.
/// \param args   Values to format.
/// \note Thread-safe, as `log`.
template <class... Args>
void warning(std::string_view source, std::format_string<Args...> fmt, Args&&... args)
{
    if (enabled(Level::warning)) {
        log(Level::warning, source, std::format(fmt, std::forward<Args>(args)...));
    }
}

/// Formats and logs a message at `Level::error`, for failures.
///
/// The arguments are formatted only when `enabled(Level::error)` holds.
///
/// \param source Component that emits the message.
/// \param fmt    Format string of `std::format`, checked at compile time.
/// \param args   Values to format.
/// \note Thread-safe, as `log`.
template <class... Args>
void error(std::string_view source, std::format_string<Args...> fmt, Args&&... args)
{
    if (enabled(Level::error)) {
        log(Level::error, source, std::format(fmt, std::forward<Args>(args)...));
    }
}

} // namespace fall_n::util
