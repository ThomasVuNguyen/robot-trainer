/**
 * mpu6050.h
 * 
 * MPU6050 6-axis IMU driver for Raspberry Pi Pico.
 */

#ifndef MPU6050_H
#define MPU6050_H

#include <stdint.h>
#include <stdbool.h>
#include "hardware/i2c.h"

// Default I2C address (AD0 = 0)
#define MPU6050_DEFAULT_ADDR 0x68
#define MPU6050_ALT_ADDR     0x69  // AD0 = 1

// Registers
#define MPU6050_SMPLRT_DIV   0x19
#define MPU6050_CONFIG       0x1A
#define MPU6050_GYRO_CONFIG  0x1B
#define MPU6050_ACCEL_CONFIG 0x1C
#define MPU6050_ACCEL_XOUT_H 0x3B
#define MPU6050_TEMP_OUT_H   0x41
#define MPU6050_GYRO_XOUT_H  0x43
#define MPU6050_PWR_MGMT_1   0x6B
#define MPU6050_PWR_MGMT_2   0x6C
#define MPU6050_WHO_AM_I     0x75

// Gyro scale settings
#define MPU6050_GYRO_FS_250   0x00
#define MPU6050_GYRO_FS_500   0x08
#define MPU6050_GYRO_FS_1000  0x10
#define MPU6050_GYRO_FS_2000  0x18

// Accel scale settings
#define MPU6050_ACCEL_FS_2G   0x00
#define MPU6050_ACCEL_FS_4G   0x08
#define MPU6050_ACCEL_FS_8G   0x10
#define MPU6050_ACCEL_FS_16G  0x18

/**
 * MPU6050 raw data structure.
 */
typedef struct {
    int16_t accel_x;
    int16_t accel_y;
    int16_t accel_z;
    int16_t temp;
    int16_t gyro_x;
    int16_t gyro_y;
    int16_t gyro_z;
} mpu6050_raw_t;

/**
 * MPU6050 scaled data structure.
 */
typedef struct {
    float accel_x;  // m/s^2
    float accel_y;
    float accel_z;
    float temp;     // Celsius
    float gyro_x;   // rad/s
    float gyro_y;
    float gyro_z;
} mpu6050_data_t;

/**
 * MPU6050 device handle.
 */
typedef struct {
    i2c_inst_t *i2c;
    uint8_t addr;
    float accel_scale;  // Scale factor for acceleration
    float gyro_scale;   // Scale factor for gyro
} mpu6050_t;

/**
 * Initialize the MPU6050.
 * 
 * @param dev Device handle to initialize
 * @param i2c I2C instance
 * @param addr I2C address
 * @return true on success
 */
bool mpu6050_init(mpu6050_t *dev, i2c_inst_t *i2c, uint8_t addr);

/**
 * Reset the MPU6050.
 * 
 * @param dev Device handle
 * @return true on success
 */
bool mpu6050_reset(mpu6050_t *dev);

/**
 * Set gyroscope scale.
 * 
 * @param dev Device handle
 * @param scale Scale setting (MPU6050_GYRO_FS_*)
 * @return true on success
 */
bool mpu6050_set_gyro_scale(mpu6050_t *dev, uint8_t scale);

/**
 * Set accelerometer scale.
 * 
 * @param dev Device handle
 * @param scale Scale setting (MPU6050_ACCEL_FS_*)
 * @return true on success
 */
bool mpu6050_set_accel_scale(mpu6050_t *dev, uint8_t scale);

/**
 * Read raw sensor data.
 * 
 * @param dev Device handle
 * @param raw Pointer to store raw data
 * @return true on success
 */
bool mpu6050_read_raw(mpu6050_t *dev, mpu6050_raw_t *raw);

/**
 * Read scaled sensor data.
 * 
 * @param dev Device handle
 * @param data Pointer to store scaled data
 * @return true on success
 */
bool mpu6050_read(mpu6050_t *dev, mpu6050_data_t *data);

/**
 * Read accelerometer only (faster).
 * 
 * @param dev Device handle
 * @param ax, ay, az Pointers to store acceleration (m/s^2)
 * @return true on success
 */
bool mpu6050_read_accel(mpu6050_t *dev, float *ax, float *ay, float *az);

/**
 * Read gyroscope only (faster).
 * 
 * @param dev Device handle
 * @param gx, gy, gz Pointers to store angular velocity (rad/s)
 * @return true on success
 */
bool mpu6050_read_gyro(mpu6050_t *dev, float *gx, float *gy, float *gz);

/**
 * Verify device is responding.
 * 
 * @param dev Device handle
 * @return true if device responds with correct WHO_AM_I value
 */
bool mpu6050_check(mpu6050_t *dev);

#endif // MPU6050_H
