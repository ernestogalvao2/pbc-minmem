#pragma once
// [2026-12-02] Per-test-binary copies of the shared input folders.
//
// The suites used to work directly in circuits/ToyExample{1,2,3}/ (committed files): they write
// MSI files there and create and delete output/.  Under `make -j4 test` the suites run in
// parallel, so one suite's remove_all(output/) could race with another suite's writes
// (filesystem_error "remove_all: No such file or directory", Abort trap).  Each binary now
// copies the folder's .qasm files once, at start-up, into build/test_dirs/<tag>/<folder>/
// and works there: the suites share no folder, and the committed folders are no longer written to.
#include <filesystem>
#include <string>

// `src` ends with '/'; `tag` is unique per test source (its file name).  Returns the copy,
// ending with '/'.
inline std::string isolated_dir(const std::string& src, const std::string& tag) {
    namespace fs = std::filesystem;
    const fs::path from(src);
    const fs::path to = fs::path("build/test_dirs") / tag / from.parent_path().filename();
    fs::remove_all(to);
    fs::create_directories(to);
    for (const auto& e : fs::directory_iterator(from))
        if (e.is_regular_file() && e.path().extension() == ".qasm")
            fs::copy_file(e.path(), to / e.path().filename());
    return to.string() + "/";
}
