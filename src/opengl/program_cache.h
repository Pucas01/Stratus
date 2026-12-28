#pragma once

#include "opengl/functions.h"

#include <filesystem>
#include <string>

namespace stratus::opengl {

class ProgramCache {
public:
    void init(const Functions& functions, const char* directory, bool es);
    bool enabled() const { return !m_directory.empty(); }
    GLuint load(const std::string& vertex, const std::string& fragment) const;
    void store(GLuint program, const std::string& vertex, const std::string& fragment) const;

private:
    std::filesystem::path path(const std::string& vertex, const std::string& fragment) const;

    const Functions* m_gl = nullptr;
    std::filesystem::path m_directory;
    std::string m_driver;
};

} // namespace stratus::opengl
