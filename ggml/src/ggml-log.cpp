#include "ggml-impl.h"

#include <cstdarg>
#include <cstdio>
#include <vector>

// The logger of ggml (its callback is kept in ggml.c: ggml_log_set / ggml_log_get). It is C++ so that a log callback that throws (a C++
// callback may) leaves nothing behind: a line of 128 characters or more is formatted into a vector, which is freed when the exception
// passes, and the va_lists are ended in this function on that path too. An allocation that fails throws std::bad_alloc. A translation
// unit of its own: a static client that logs does not pull in the terminate handler of ggml.cpp.
void ggml_log_internal(enum ggml_log_level level, const char * format, ...) {
    if (format == NULL) {
        return;
    }
    ggml_log_callback log_callback = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&log_callback, &user_data);
    va_list args;
    va_start(args, format);
    va_list args_copy;
    va_copy(args_copy, args);
    try {
        char buffer[128];
        int len = vsnprintf(buffer, 128, format, args);
        if (len < 128) {
            log_callback(level, buffer, user_data);
        } else {
            std::vector<char> buffer2(len + 1);
            vsnprintf(buffer2.data(), len + 1, format, args_copy);
            buffer2[len] = 0;
            log_callback(level, buffer2.data(), user_data);
        }
    } catch (...) {
        va_end(args_copy);
        va_end(args);
        throw;
    }
    va_end(args_copy);
    va_end(args);
}
