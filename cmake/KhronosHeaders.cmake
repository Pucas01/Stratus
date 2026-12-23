set(STRATUS_OPENGL_REGISTRY_COMMIT 6af574a14089ccfee87efe230ebcdd8742859813)
set(STRATUS_EGL_REGISTRY_COMMIT aa39a34729e6d20b0b982e279c351976a5c91075)
set(STRATUS_KHRONOS_DIR "${CMAKE_CURRENT_BINARY_DIR}/khronos")

function(stratus_fetch_header registry commit path output)
    set(destination "${STRATUS_KHRONOS_DIR}/${output}")
    if(EXISTS "${destination}")
        return()
    endif()
    set(url "https://raw.githubusercontent.com/KhronosGroup/${registry}/${commit}/${path}")
    file(DOWNLOAD "${url}" "${destination}" STATUS status)
    list(GET status 0 code)
    if(NOT code EQUAL 0)
        file(REMOVE "${destination}")
        message(FATAL_ERROR "Could not download ${url}: ${status}")
    endif()
endfunction()

stratus_fetch_header(OpenGL-Registry ${STRATUS_OPENGL_REGISTRY_COMMIT}
    api/GL/glcorearb.h GL/glcorearb.h)
stratus_fetch_header(OpenGL-Registry ${STRATUS_OPENGL_REGISTRY_COMMIT}
    api/GL/wglext.h GL/wglext.h)
stratus_fetch_header(EGL-Registry ${STRATUS_EGL_REGISTRY_COMMIT}
    api/KHR/khrplatform.h KHR/khrplatform.h)
