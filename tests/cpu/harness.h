// Minimal single-binary test harness (no external deps).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace ember_test {

struct Case {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<Case>& cases() {
    static std::vector<Case> v;
    return v;
}
inline int& failures() {
    static int f = 0;
    return f;
}
inline std::string& context() {
    static std::string c;
    return c;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        cases().push_back({name, std::move(fn)});
    }
};

#define EMBER_TEST(name)                                                                 \
    static void ember_test_fn_##name();                                                  \
    static ::ember_test::Registrar ember_test_reg_##name(#name, ember_test_fn_##name);   \
    static void ember_test_fn_##name()

inline void fail(const std::string& msg) {
    ++failures();
    std::fprintf(stderr, "FAIL [%s] %s%s%s\n", context().c_str(),
                 msg.c_str(), "", "");
}

inline int run_all() {
    for (const auto& c : cases()) {
        context() = c.name;
        const int before = failures();
        c.fn();
        if (failures() == before) {
            std::printf("ok   %s\n", c.name.c_str());
        }
    }
    std::printf("%s: %zu cases, %d failure%s\n",
                failures() == 0 ? "PASS" : "FAIL", cases().size(), failures(),
                failures() == 1 ? "" : "s");
    return failures() == 0 ? 0 : 1;
}

// ---- assertions -------------------------------------------------------------
inline void expect_true(bool cond, const std::string& what) {
    if (!cond) fail("expected true: " + what);
}
inline void expect_eq(uint64_t a, uint64_t b, const char* what) {
    if (a != b) {
        std::ostringstream o;
        o << what << ": " << a << " != " << b;
        fail(o.str());
    }
}
inline void expect_eq_i(int64_t a, int64_t b, const char* what) {
    if (a != b) {
        std::ostringstream o;
        o << what << ": " << a << " != " << b;
        fail(o.str());
    }
}
inline void expect_eq_str(const std::string& a, const std::string& b, const char* what) {
    if (a != b) {
        fail(std::string(what) + ": '" + a + "' != '" + b + "'");
    }
}
inline void expect_near(double a, double b, double tol, const char* what) {
    double d = a > b ? a - b : b - a;
    if (d > tol) {
        std::ostringstream o;
        o << what << ": " << a << " vs " << b << " (tol " << tol << ")";
        fail(o.str());
    }
}
template <typename Ex>
void expect_throw(const std::function<void()>& fn, const char* substr, const char* what) {
    try {
        fn();
        fail(std::string(what) + ": expected an exception containing '" + substr + "', none thrown");
    } catch (const Ex& e) {
        const std::string msg = e.what();
        if (substr && msg.find(substr) == std::string::npos) {
            fail(std::string(what) + ": exception message '" + msg + "' does not contain '" + substr + "'");
        }
    } catch (const std::exception& e) {
        fail(std::string(what) + ": wrong exception type: " + e.what());
    }
}

} // namespace ember_test

#define EXPECT_THROW_MSG(fn, substr, what) \
    ::ember_test::expect_throw<std::runtime_error>(fn, substr, what)
