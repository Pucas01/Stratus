#include "opengl/program_cache.h"
#include "file_cache.h"
#include "stratus/log.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace stratus::opengl {
namespace {

struct Header {
    uint32_t magic = 0;
    uint32_t format = 0;
    uint32_t length = 0;
    uint32_t checksum = 0;
};

constexpr uint32_t kMagic = 0x31504753;

uint32_t checksum(const char* data, size_t size) {
    uint32_t hash = 0x811C9DC5;
    for (size_t i = 0; i < size; ++i)
        hash = (hash ^ static_cast<uint8_t>(data[i])) * 0x01000193;
    return hash;
}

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

std::filesystem::path ProgramCache::path(const std::string& vertex,
                                         const std::string& fragment) const {
    return m_directory / cacheFileName({m_driver, vertex, fragment}, "glbin");
}

GLuint ProgramCache::load(const std::string& vertex, const std::string& fragment) const {
    std::ifstream file(path(vertex, fragment), std::ios::binary);
    if (!file) return 0;
    const std::vector<char> data(std::istreambuf_iterator<char>(file), {});
    Header header;
    if (data.size() <= sizeof(header)) return 0;
    std::memcpy(&header, data.data(), sizeof(header));
    const char* binary = data.data() + sizeof(header);
    if (header.magic != kMagic || header.length != data.size() - sizeof(header) ||
        header.checksum != checksum(binary, header.length))
        return 0;

    const GLuint program = m_gl->CreateProgram();
    m_gl->ProgramBinary(program, header.format, binary, static_cast<GLsizei>(header.length));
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
    std::vector<char> data(sizeof(Header) + static_cast<size_t>(length));
    char* binary = data.data() + sizeof(Header);
    GLsizei written = 0;
    GLenum format = 0;
    m_gl->GetProgramBinary(program, length, &written, &format, binary);
    if (written <= 0) return;
    const Header header{kMagic, format, static_cast<uint32_t>(written),
                        checksum(binary, static_cast<size_t>(written))};
    std::memcpy(data.data(), &header, sizeof(header));
    data.resize(sizeof(Header) + static_cast<size_t>(written));
    if (!writeCacheFile(path(vertex, fragment), std::as_bytes(std::span(data))))
        logging::warn("gl", "could not write the program cache");
}

} // namespace stratus::opengl
