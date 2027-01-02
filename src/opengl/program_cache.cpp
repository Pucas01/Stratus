#include "opengl/program_cache.h"
#include "file_cache.h"
#include "stratus/log.h"

#include <cstring>
#include <vector>

namespace stratus::opengl {
namespace {

using Format = uint32_t;

} // namespace

void ProgramCache::init(const Functions& functions, const char* directory, bool es) {
    if (kWebGl || !directory || !directory[0] || !functions.GetProgramBinary ||
        !functions.ProgramBinary || !functions.ProgramParameteri)
        return;
    GLint formats = 0;
    functions.GetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &formats);
    if (formats <= 0) return;
    m_gl = &functions;
    m_directory = std::filesystem::path(reinterpret_cast<const char8_t*>(directory));
    m_driver = es ? "es" : "gl";
    for (const GLenum name : {GL_VENDOR, GL_RENDERER, GL_VERSION}) {
        const auto* text = reinterpret_cast<const char*>(functions.GetString(name));
        m_driver += '\n';
        m_driver += text ? text : "";
    }
}

std::string ProgramCache::name(const std::string& vertex, const std::string& fragment) const {
    return cacheFileName({m_driver, vertex, fragment}, "glbin");
}

GLuint ProgramCache::load(const std::string& vertex, const std::string& fragment) const {
    const std::vector<std::byte> data = readCache(m_directory, name(vertex, fragment));
    Format format = 0;
    if (data.size() <= sizeof(format)) return 0;
    std::memcpy(&format, data.data(), sizeof(format));

    const GLuint program = m_gl->CreateProgram();
    m_gl->ProgramBinary(program, format, data.data() + sizeof(format),
                        static_cast<GLsizei>(data.size() - sizeof(format)));
    GLint linked = 0;
    m_gl->GetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked) return program;
    m_gl->DeleteProgram(program);
    return 0;
}

void ProgramCache::store(GLuint program, const std::string& vertex,
                         const std::string& fragment) const {
    GLint length = 0;
    m_gl->GetProgramiv(program, GL_PROGRAM_BINARY_LENGTH, &length);
    if (length <= 0) return;
    std::vector<std::byte> data(sizeof(Format) + static_cast<size_t>(length));
    std::byte* binary = data.data() + sizeof(Format);
    GLsizei written = 0;
    GLenum format = 0;
    m_gl->GetProgramBinary(program, length, &written, &format, binary);
    if (written <= 0) return;
    const Format stored = format;
    std::memcpy(data.data(), &stored, sizeof(stored));
    data.resize(sizeof(Format) + static_cast<size_t>(written));
    if (!writeCache(m_directory, name(vertex, fragment), data))
        logging::warn("gl", "could not write the program cache");
}

} // namespace stratus::opengl
