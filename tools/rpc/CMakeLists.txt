set(TARGET ggml-rpc-server)
add_executable(${TARGET} rpc-server.cpp)
target_link_libraries(${TARGET} PRIVATE ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_BUILD_TESTS AND UNIX AND NOT GGML_BACKEND_DL)
    add_executable(test-rpc-multi-server ${PROJECT_SOURCE_DIR}/tests/test-rpc-multi-server.cpp)
    target_link_libraries(test-rpc-multi-server PRIVATE ggml ggml-rpc)
    target_include_directories(test-rpc-multi-server PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(
        NAME test-rpc-multi-server
        COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test-rpc-multi-server.sh
            $<TARGET_FILE:ggml-rpc-server>
            $<TARGET_FILE:test-rpc-multi-server>)
    set_property(TEST test-rpc-multi-server PROPERTY LABELS main)

    add_executable(test-rpc-rx-reassembly ${PROJECT_SOURCE_DIR}/tests/test-rpc-rx-reassembly.cpp)
    target_include_directories(test-rpc-rx-reassembly PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(NAME test-rpc-rx-reassembly COMMAND test-rpc-rx-reassembly)
    set_property(TEST test-rpc-rx-reassembly PROPERTY LABELS main)

    add_executable(test-rpc-link-params ${PROJECT_SOURCE_DIR}/tests/test-rpc-link-params.cpp)
    target_include_directories(test-rpc-link-params PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(NAME test-rpc-link-params COMMAND test-rpc-link-params)
    set_property(TEST test-rpc-link-params PROPERTY LABELS main)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
