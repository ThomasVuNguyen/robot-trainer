cmake_minimum_required(VERSION 3.13)

# Initialize Pico SDK (must be before project)
include(pico_sdk_import.cmake)

project(robot_brain C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# Initialize the Pico SDK
pico_sdk_init()

# Add executable
add_executable(robot_brain
    src/main.c
    src/sensors/mpu6050.c
    src/actuators/pca9685.c
    src/policy_inference.c
)

# Include directories
target_include_directories(robot_brain PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Link libraries
target_link_libraries(robot_brain
    pico_stdlib
    hardware_i2c
    hardware_adc
    hardware_gpio
)

# Enable USB output, disable UART output
pico_enable_stdio_usb(robot_brain 1)
pico_enable_stdio_uart(robot_brain 0)

# Create extra outputs (UF2 for drag-and-drop programming)
pico_add_extra_outputs(robot_brain)

# Custom target to flash the device
add_custom_target(flash
    COMMAND picotool load ${CMAKE_BINARY_DIR}/robot_brain.uf2
    DEPENDS robot_brain
    COMMENT "Flashing robot_brain.uf2 to Pico"
)
