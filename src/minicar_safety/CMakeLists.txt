cmake_minimum_required(VERSION 3.16)
project(minicar_safety CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)

add_library(${PROJECT_NAME} INTERFACE)
target_include_directories(${PROJECT_NAME} INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(safety_filter_node src/safety_filter_node.cpp)
target_link_libraries(safety_filter_node ${PROJECT_NAME})
ament_target_dependencies(safety_filter_node rclcpp geometry_msgs std_msgs std_srvs)

add_executable(safety_filter_replay src/safety_filter_replay.cpp)
target_link_libraries(safety_filter_replay ${PROJECT_NAME})

install(DIRECTORY include/ DESTINATION include)
install(TARGETS safety_filter_node safety_filter_replay DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_gtest(test_safety_filter test/test_safety_filter.cpp)
  target_link_libraries(test_safety_filter ${PROJECT_NAME})
  ament_add_pytest_test(test_parity test/test_parity.py
    ENV SAFETY_REPLAY=$<TARGET_FILE:safety_filter_replay>
    TIMEOUT 120)
endif()

ament_export_include_directories(include)
ament_package()
