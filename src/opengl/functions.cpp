#include "opengl/functions.h"
#include "stratus/log.h"

namespace stratus::opengl {

bool loadFunctions(const platform::IGlContext& context, Functions& functions) {
#define STRATUS_GL_LOAD(type, name)                                                                \
    functions.name = reinterpret_cast<type>(context.procAddress("gl" #name));                      \
    if (!functions.name) {                                                                         \
        logging::error("gl", "gl" #name " is missing");                                            \
        return false;                                                                              \
    }
    STRATUS_GL_FUNCTIONS(STRATUS_GL_LOAD)
#undef STRATUS_GL_LOAD
    functions.BufferStorage =
        reinterpret_cast<BufferStorageFn>(context.procAddress("glBufferStorage"));
    if (!functions.BufferStorage)
        functions.BufferStorage =
            reinterpret_cast<BufferStorageFn>(context.procAddress("glBufferStorageEXT"));
#if !defined(__ANDROID__)
    functions.PolygonMode =
        reinterpret_cast<PFNGLPOLYGONMODEPROC>(context.procAddress("glPolygonMode"));
#endif
    return true;
}

} // namespace stratus::opengl
