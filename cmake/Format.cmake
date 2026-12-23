find_program(STRATUS_CLANG_FORMAT clang-format)

if(STRATUS_CLANG_FORMAT)
    file(GLOB_RECURSE STRATUS_FORMAT_FILES CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/include/*.h"
        "${PROJECT_SOURCE_DIR}/src/*.h"
        "${PROJECT_SOURCE_DIR}/src/*.cpp"
        "${PROJECT_SOURCE_DIR}/examples/*.h"
        "${PROJECT_SOURCE_DIR}/examples/*.cpp"
        "${PROJECT_SOURCE_DIR}/tests/*.cpp")
    add_custom_target(format
        COMMAND "${STRATUS_CLANG_FORMAT}" -i ${STRATUS_FORMAT_FILES}
        VERBATIM)
    add_custom_target(format-check
        COMMAND "${STRATUS_CLANG_FORMAT}" --dry-run --Werror ${STRATUS_FORMAT_FILES}
        VERBATIM)
endif()
