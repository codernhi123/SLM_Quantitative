cmake_minimum_required(VERSION 3.18)
project(slm_quantitative LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Writes build/compile_commands.json so the editor sees the same include paths as the compiler.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

enable_testing()

add_library(slm_bpe src/tokenizer/bpe.cpp)
target_include_directories(slm_bpe PUBLIC src)
add_library(slm_word_level src/tokenizer/word_level.cpp)
target_include_directories(slm_word_level PUBLIC src)
add_library(slm_config src/training/config.cpp)
target_include_directories(slm_config PUBLIC src)
add_executable(train_tokenizer scripts/train_tokenizer.cpp)
target_link_libraries(train_tokenizer PRIVATE slm_bpe slm_word_level slm_config)

add_executable(test_bpe tests/test_bpe.cpp)
target_link_libraries(test_bpe PRIVATE slm_bpe)
add_test(NAME bpe COMMAND test_bpe)

add_executable(test_word_level tests/test_word_level.cpp)
target_link_libraries(test_word_level PRIVATE slm_word_level)
add_test(NAME word_level COMMAND test_word_level)

add_executable(test_config tests/test_config.cpp)
target_link_libraries(test_config PRIVATE slm_config)
add_test(NAME config COMMAND test_config)

option(BPE_ONLY "Build just the tokenizer and its tests without LibTorch" OFF)
if(BPE_ONLY)
  return()
endif()

# Point CMake at LibTorch with -DCMAKE_PREFIX_PATH=... (see README).
find_package(Torch REQUIRED)

add_library(slm
  src/bert/encoder/attention.cpp
  src/bert/encoder/multi_head_attention.cpp
  src/bert/encoder/add_norm.cpp
  src/bert/encoder/encoder_block.cpp
  src/bert/tokenizer/token_embedding.cpp
  src/bert/positional/positional_encoding.cpp
  src/bert/classifier/classifier_head.cpp
  src/bert/bert.cpp
  src/training/toygen/data_generator.cpp
  src/training/phrasebank.cpp
  src/training/adam.cpp
  src/training/train.cpp)
target_include_directories(slm PUBLIC src)
target_link_libraries(slm PUBLIC slm_bpe slm_word_level slm_config "${TORCH_LIBRARIES}")

add_executable(slm_train src/main.cpp)
target_link_libraries(slm_train PRIVATE slm)

add_executable(phrasebank_smoke scripts/phrasebank_smoke.cpp)
target_link_libraries(phrasebank_smoke PRIVATE slm)

add_executable(train_phrasebank scripts/train_phrasebank.cpp)
target_link_libraries(train_phrasebank PRIVATE slm)

add_executable(test_attention tests/test_attention.cpp)
target_link_libraries(test_attention PRIVATE slm)
add_test(NAME attention COMMAND test_attention)

add_executable(test_multi_head_attention tests/test_multi_head_attention.cpp)
target_link_libraries(test_multi_head_attention PRIVATE slm)
add_test(NAME multi_head_attention COMMAND test_multi_head_attention)

add_executable(test_add_norm tests/test_add_norm.cpp)
target_link_libraries(test_add_norm PRIVATE slm)
add_test(NAME add_norm COMMAND test_add_norm)

add_executable(test_encoder_block tests/test_encoder_block.cpp)
target_link_libraries(test_encoder_block PRIVATE slm)
add_test(NAME encoder_block COMMAND test_encoder_block)

add_executable(test_token_embedding tests/test_token_embedding.cpp)
target_link_libraries(test_token_embedding PRIVATE slm)
add_test(NAME token_embedding COMMAND test_token_embedding)

add_executable(test_positional_encoding tests/test_positional_encoding.cpp)
target_link_libraries(test_positional_encoding PRIVATE slm)
add_test(NAME positional_encoding COMMAND test_positional_encoding)

add_executable(test_classifier_head tests/test_classifier_head.cpp)
target_link_libraries(test_classifier_head PRIVATE slm)
add_test(NAME classifier_head COMMAND test_classifier_head)

add_executable(test_bert tests/test_bert.cpp)
target_link_libraries(test_bert PRIVATE slm)
add_test(NAME bert COMMAND test_bert)

# Windows only: the LibTorch DLLs must sit next to the test executable.
if(MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET test_attention POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS}
            $<TARGET_FILE_DIR:test_attention>)
endif()
