#include "opengl/functions.h"
#include "stratus/log.h"

namespace stratus::opengl {

bool loadFunctions(const platform::IGlContext& context, Functions& functions) {
#define STRATUS_GL_LOAD(type, name)                                                                \
    functions.name = reinterpret_cast<type>(context.procAddress("gl" #name));                      \
    if (!functions.name && !kWebGl) {                                                              \
        logging::error("gl", "gl" #name " is missing");                                            \
        return false;                                                                              \
    }
    STRATUS_GL_FUNCTIONS(STRATUS_GL_LOAD)
#undef STRATUS_GL_LOAD
#define STRATUS_GL_LOAD_DEBUG(type, name)                                                          \
    functions.name = reinterpret_cast<type>(context.procAddress("gl" #name));                      \
    if (!functions.name)                                                                           \
        functions.name = reinterpret_cast<type>(context.procAddress("gl" #name "KHR"));
    STRATUS_GL_LOAD_DEBUG(PFNGLGETPROGRAMBINARYPROC, GetProgramBinary)
    STRATUS_GL_LOAD_DEBUG(PFNGLPROGRAMBINARYPROC, ProgramBinary)
    STRATUS_GL_LOAD_DEBUG(PFNGLPROGRAMPARAMETERIPROC, ProgramParameteri)
    STRATUS_GL_LOAD_DEBUG(PFNGLOBJECTLABELPROC, ObjectLabel)
    STRATUS_GL_LOAD_DEBUG(PFNGLPUSHDEBUGGROUPPROC, PushDebugGroup)
    STRATUS_GL_LOAD_DEBUG(PFNGLPOPDEBUGGROUPPROC, PopDebugGroup)
    functions.GenQueries =
        reinterpret_cast<PFNGLGENQUERIESPROC>(context.procAddress("glGenQueries"));
    functions.DeleteQueries =
        reinterpret_cast<PFNGLDELETEQUERIESPROC>(context.procAddress("glDeleteQueries"));
    STRATUS_GL_LOAD_DEBUG(QueryCounterFn, QueryCounter)
    STRATUS_GL_LOAD_DEBUG(GetQueryObjectui64vFn, GetQueryObjectui64v)
    if (!functions.QueryCounter)
        functions.QueryCounter =
            reinterpret_cast<QueryCounterFn>(context.procAddress("glQueryCounterEXT"));
    if (!functions.GetQueryObjectui64v)
        functions.GetQueryObjectui64v = reinterpret_cast<GetQueryObjectui64vFn>(
            context.procAddress("glGetQueryObjectui64vEXT"));
#undef STRATUS_GL_LOAD_DEBUG
    functions.BufferStorage =
        reinterpret_cast<BufferStorageFn>(context.procAddress("glBufferStorage"));
    if (!functions.BufferStorage)
        functions.BufferStorage =
            reinterpret_cast<BufferStorageFn>(context.procAddress("glBufferStorageEXT"));
    functions.ViewportIndexedf =
        reinterpret_cast<ViewportIndexedfFn>(context.procAddress("glViewportIndexedf"));
    if (!functions.ViewportIndexedf)
        functions.ViewportIndexedf =
            reinterpret_cast<ViewportIndexedfFn>(context.procAddress("glViewportIndexedfOES"));
    functions.CopyImageSubData =
        reinterpret_cast<PFNGLCOPYIMAGESUBDATAPROC>(context.procAddress("glCopyImageSubData"));
    if (!functions.CopyImageSubData)
        functions.CopyImageSubData = reinterpret_cast<PFNGLCOPYIMAGESUBDATAPROC>(
            context.procAddress("glCopyImageSubDataEXT"));
#if !defined(__ANDROID__) && !defined(__EMSCRIPTEN__)
    functions.PolygonMode =
        reinterpret_cast<PFNGLPOLYGONMODEPROC>(context.procAddress("glPolygonMode"));
#endif
    return true;
}

} // namespace stratus::opengl
