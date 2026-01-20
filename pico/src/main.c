/**
 * main.c
 * 
 * Robot brain - Main control loop for Raspberry Pi Pico.
 * 
 * Reads sensors, runs neural network inference, and drives servos.
 */

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "pico/stdlib.h"
#include "hardware/i2c.h"
#include "hardware/adc.h"
#include "hardware/gpio.h"

#include "sensors/mpu6050.h"
#include "actuators/pca9685.h"
#include "model_weights.h"

// ══════════════════════════════════════════════════════════════════
// Configuration
// ══════════════════════════════════════════════════════════════════

// I2C configuration
#define I2C_PORT i2c0
#define I2C_SDA_PIN 0
#define I2C_SCL_PIN 1
#define I2C_FREQ_HZ 400000

// Control loop frequency (Hz)
#define CONTROL_FREQ_HZ 50
#define CONTROL_PERIOD_US (1000000 / CONTROL_FREQ_HZ)

// Number of servos
#define NUM_SERVOS 6

// Servo pulse widths (microseconds)
#define SERVO_MIN_PULSE 500
#define SERVO_MAX_PULSE 2500

// ADC pins for force sensors
#define FSR_LEFT_PIN 26   // ADC0
#define FSR_RIGHT_PIN 27  // ADC1

// LED pin for status
#define LED_PIN 25

// ══════════════════════════════════════════════════════════════════
// Global state
// ══════════════════════════════════════════════════════════════════

static mpu6050_t imu;
static pca9685_t servo_driver;

// Observation buffer
static float observations[POLICY_INPUT_DIM];

// Action buffer
static float actions[POLICY_OUTPUT_DIM];

// Joint positions (radians)
static float joint_positions[NUM_SERVOS];

// ══════════════════════════════════════════════════════════════════
// Sensor functions
// ══════════════════════════════════════════════════════════════════

/**
 * Initialize all sensors.
 */
static bool init_sensors(void) {
    // Initialize MPU6050
    if (!mpu6050_init(&imu, I2C_PORT, MPU6050_DEFAULT_ADDR)) {
        printf("Failed to initialize MPU6050\n");
        return false;
    }
    printf("MPU6050 initialized\n");
    
    // Initialize ADC for force sensors
    adc_init();
    adc_gpio_init(FSR_LEFT_PIN);
    adc_gpio_init(FSR_RIGHT_PIN);
    printf("ADC initialized\n");
    
    return true;
}

/**
 * Read all sensors and populate observation buffer.
 */
static void read_sensors(void) {
    int obs_idx = 0;
    
    // Read IMU (9 values: roll, pitch, yaw, gx, gy, gz, ax, ay, az)
    mpu6050_data_t imu_data;
    if (mpu6050_read(&imu, &imu_data)) {
        // Approximate orientation from accelerometer
        float roll = atan2f(imu_data.accel_y, imu_data.accel_z);
        float pitch = atan2f(-imu_data.accel_x, 
                             sqrtf(imu_data.accel_y * imu_data.accel_y + 
                                   imu_data.accel_z * imu_data.accel_z));
        float yaw = 0;  // Can't determine from accelerometer alone
        
        observations[obs_idx++] = roll;
        observations[obs_idx++] = pitch;
        observations[obs_idx++] = yaw;
        observations[obs_idx++] = imu_data.gyro_x;
        observations[obs_idx++] = imu_data.gyro_y;
        observations[obs_idx++] = imu_data.gyro_z;
        observations[obs_idx++] = imu_data.accel_x;
        observations[obs_idx++] = imu_data.accel_y;
        observations[obs_idx++] = imu_data.accel_z;
    } else {
        // Zero out if read failed
        for (int i = 0; i < 9; i++) {
            observations[obs_idx++] = 0;
        }
    }
    
    // Read force sensors (2 values)
    adc_select_input(0);  // FSR left (ADC0)
    float fsr_left = adc_read() / 4095.0f;
    observations[obs_idx++] = fsr_left;
    
    adc_select_input(1);  // FSR right (ADC1)
    float fsr_right = adc_read() / 4095.0f;
    observations[obs_idx++] = fsr_right;
    
    // Add joint positions (6 values)
    for (int i = 0; i < NUM_SERVOS; i++) {
        observations[obs_idx++] = joint_positions[i];
    }
    
    // Add joint velocities (6 values, estimated as 0 for now)
    for (int i = 0; i < NUM_SERVOS; i++) {
        observations[obs_idx++] = 0;  // TODO: Estimate from position history
    }
}

// ══════════════════════════════════════════════════════════════════
// Actuator functions
// ══════════════════════════════════════════════════════════════════

/**
 * Initialize actuators.
 */
static bool init_actuators(void) {
    // Initialize PCA9685 servo driver
    if (!pca9685_init(&servo_driver, I2C_PORT, PCA9685_DEFAULT_ADDR, 50)) {
        printf("Failed to initialize PCA9685\n");
        return false;
    }
    printf("PCA9685 initialized\n");
    
    // Center all servos
    for (int i = 0; i < NUM_SERVOS; i++) {
        pca9685_set_servo_angle(&servo_driver, i, 90, SERVO_MIN_PULSE, SERVO_MAX_PULSE);
        joint_positions[i] = 0;
    }
    
    return true;
}

/**
 * Apply actions to servos.
 */
static void apply_actions(void) {
    for (int i = 0; i < NUM_SERVOS && i < POLICY_OUTPUT_DIM; i++) {
        // Actions are in range [-1, 1]
        float action = actions[i];
        
        // Clamp to valid range
        if (action < -1.0f) action = -1.0f;
        if (action > 1.0f) action = 1.0f;
        
        // Convert to servo angle (map -1..1 to min..max angle)
        // For now, assume ±45 degrees from center
        float angle = 90 + action * 45;
        
        pca9685_set_servo_angle(&servo_driver, i, angle, 
                                 SERVO_MIN_PULSE, SERVO_MAX_PULSE);
        
        // Update joint position (in radians)
        joint_positions[i] = action * 0.785f;  // ±45 deg = ±0.785 rad
    }
}

// ══════════════════════════════════════════════════════════════════
// Neural network inference
// ══════════════════════════════════════════════════════════════════

// Declare the forward function from model_weights.h
extern void policy_forward(const float* obs, float* actions);

/**
 * Run policy inference.
 */
static void run_inference(void) {
    policy_forward(observations, actions);
}

// ══════════════════════════════════════════════════════════════════
// Main
// ══════════════════════════════════════════════════════════════════

int main(void) {
    // Initialize stdio
    stdio_init_all();
    sleep_ms(2000);  // Wait for USB serial
    
    printf("\n");
    printf("════════════════════════════════════════\n");
    printf("  Robot Brain - Raspberry Pi Pico\n");
    printf("════════════════════════════════════════\n");
    printf("\n");
    
    // Initialize LED
    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);
    
    // Initialize I2C
    i2c_init(I2C_PORT, I2C_FREQ_HZ);
    gpio_set_function(I2C_SDA_PIN, GPIO_FUNC_I2C);
    gpio_set_function(I2C_SCL_PIN, GPIO_FUNC_I2C);
    gpio_pull_up(I2C_SDA_PIN);
    gpio_pull_up(I2C_SCL_PIN);
    printf("I2C initialized at %d Hz\n", I2C_FREQ_HZ);
    
    // Initialize sensors
    if (!init_sensors()) {
        printf("Sensor initialization failed!\n");
        while (1) {
            gpio_put(LED_PIN, 1);
            sleep_ms(100);
            gpio_put(LED_PIN, 0);
            sleep_ms(100);
        }
    }
    
    // Initialize actuators
    if (!init_actuators()) {
        printf("Actuator initialization failed!\n");
        while (1) {
            gpio_put(LED_PIN, 1);
            sleep_ms(200);
            gpio_put(LED_PIN, 0);
            sleep_ms(200);
        }
    }
    
    printf("\nStarting control loop at %d Hz\n", CONTROL_FREQ_HZ);
    printf("Input dim: %d, Output dim: %d\n", 
           policy_get_input_dim(), policy_get_output_dim());
    printf("\n");
    
    // Main control loop
    uint32_t loop_count = 0;
    absolute_time_t next_loop = get_absolute_time();
    
    while (1) {
        // Wait for next loop iteration
        sleep_until(next_loop);
        next_loop = delayed_by_us(next_loop, CONTROL_PERIOD_US);
        
        // Toggle LED every second
        if (loop_count % CONTROL_FREQ_HZ == 0) {
            gpio_put(LED_PIN, !gpio_get(LED_PIN));
        }
        
        // Read sensors
        read_sensors();
        
        // Run neural network
        run_inference();
        
        // Apply actions
        apply_actions();
        
        // Debug output every second
        if (loop_count % CONTROL_FREQ_HZ == 0) {
            printf("Step %lu | Roll: %.2f | Actions: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]\n",
                   loop_count,
                   observations[0],  // roll
                   actions[0], actions[1], actions[2],
                   actions[3], actions[4], actions[5]);
        }
        
        loop_count++;
    }
    
    return 0;
}
