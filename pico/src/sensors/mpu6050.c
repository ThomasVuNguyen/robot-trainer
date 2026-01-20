/**
 * mpu6050.c
 * 
 * MPU6050 6-axis IMU driver implementation.
 */

#include "mpu6050.h"
#include "pico/stdlib.h"
#include <string.h>
#include <math.h>

// Conversion constants
#define GRAVITY 9.80665f
#define DEG_TO_RAD (3.14159265359f / 180.0f)

/**
 * Write a register value.
 */
static bool write_reg(mpu6050_t *dev, uint8_t reg, uint8_t value) {
    uint8_t buf[2] = {reg, value};
    int ret = i2c_write_blocking(dev->i2c, dev->addr, buf, 2, false);
    return ret == 2;
}

/**
 * Read a register value.
 */
static bool read_reg(mpu6050_t *dev, uint8_t reg, uint8_t *value) {
    int ret = i2c_write_blocking(dev->i2c, dev->addr, &reg, 1, true);
    if (ret != 1) return false;
    
    ret = i2c_read_blocking(dev->i2c, dev->addr, value, 1, false);
    return ret == 1;
}

/**
 * Read multiple bytes.
 */
static bool read_bytes(mpu6050_t *dev, uint8_t reg, uint8_t *buf, size_t len) {
    int ret = i2c_write_blocking(dev->i2c, dev->addr, &reg, 1, true);
    if (ret != 1) return false;
    
    ret = i2c_read_blocking(dev->i2c, dev->addr, buf, len, false);
    return ret == (int)len;
}

bool mpu6050_init(mpu6050_t *dev, i2c_inst_t *i2c, uint8_t addr) {
    dev->i2c = i2c;
    dev->addr = addr;
    dev->accel_scale = GRAVITY / 16384.0f;  // 2G default
    dev->gyro_scale = DEG_TO_RAD / 131.0f;  // 250 dps default
    
    // Check device is responding
    if (!mpu6050_check(dev)) {
        return false;
    }
    
    // Wake up device (clear sleep bit)
    if (!write_reg(dev, MPU6050_PWR_MGMT_1, 0x00)) {
        return false;
    }
    sleep_ms(100);
    
    // Set sample rate divider (1kHz / (1 + div))
    write_reg(dev, MPU6050_SMPLRT_DIV, 0x00);  // 1kHz
    
    // Set DLPF to 42Hz bandwidth
    write_reg(dev, MPU6050_CONFIG, 0x03);
    
    // Set gyro scale (250 dps)
    mpu6050_set_gyro_scale(dev, MPU6050_GYRO_FS_250);
    
    // Set accel scale (2G)
    mpu6050_set_accel_scale(dev, MPU6050_ACCEL_FS_2G);
    
    return true;
}

bool mpu6050_reset(mpu6050_t *dev) {
    // Set reset bit
    if (!write_reg(dev, MPU6050_PWR_MGMT_1, 0x80)) {
        return false;
    }
    sleep_ms(100);
    
    // Clear sleep mode
    return write_reg(dev, MPU6050_PWR_MGMT_1, 0x00);
}

bool mpu6050_set_gyro_scale(mpu6050_t *dev, uint8_t scale) {
    if (!write_reg(dev, MPU6050_GYRO_CONFIG, scale)) {
        return false;
    }
    
    // Update scale factor
    switch (scale) {
        case MPU6050_GYRO_FS_250:
            dev->gyro_scale = DEG_TO_RAD / 131.0f;
            break;
        case MPU6050_GYRO_FS_500:
            dev->gyro_scale = DEG_TO_RAD / 65.5f;
            break;
        case MPU6050_GYRO_FS_1000:
            dev->gyro_scale = DEG_TO_RAD / 32.8f;
            break;
        case MPU6050_GYRO_FS_2000:
            dev->gyro_scale = DEG_TO_RAD / 16.4f;
            break;
    }
    
    return true;
}

bool mpu6050_set_accel_scale(mpu6050_t *dev, uint8_t scale) {
    if (!write_reg(dev, MPU6050_ACCEL_CONFIG, scale)) {
        return false;
    }
    
    // Update scale factor
    switch (scale) {
        case MPU6050_ACCEL_FS_2G:
            dev->accel_scale = GRAVITY / 16384.0f;
            break;
        case MPU6050_ACCEL_FS_4G:
            dev->accel_scale = GRAVITY / 8192.0f;
            break;
        case MPU6050_ACCEL_FS_8G:
            dev->accel_scale = GRAVITY / 4096.0f;
            break;
        case MPU6050_ACCEL_FS_16G:
            dev->accel_scale = GRAVITY / 2048.0f;
            break;
    }
    
    return true;
}

bool mpu6050_read_raw(mpu6050_t *dev, mpu6050_raw_t *raw) {
    uint8_t buf[14];
    
    if (!read_bytes(dev, MPU6050_ACCEL_XOUT_H, buf, 14)) {
        return false;
    }
    
    raw->accel_x = (buf[0] << 8) | buf[1];
    raw->accel_y = (buf[2] << 8) | buf[3];
    raw->accel_z = (buf[4] << 8) | buf[5];
    raw->temp    = (buf[6] << 8) | buf[7];
    raw->gyro_x  = (buf[8] << 8) | buf[9];
    raw->gyro_y  = (buf[10] << 8) | buf[11];
    raw->gyro_z  = (buf[12] << 8) | buf[13];
    
    return true;
}

bool mpu6050_read(mpu6050_t *dev, mpu6050_data_t *data) {
    mpu6050_raw_t raw;
    
    if (!mpu6050_read_raw(dev, &raw)) {
        return false;
    }
    
    data->accel_x = raw.accel_x * dev->accel_scale;
    data->accel_y = raw.accel_y * dev->accel_scale;
    data->accel_z = raw.accel_z * dev->accel_scale;
    data->temp = raw.temp / 340.0f + 36.53f;
    data->gyro_x = raw.gyro_x * dev->gyro_scale;
    data->gyro_y = raw.gyro_y * dev->gyro_scale;
    data->gyro_z = raw.gyro_z * dev->gyro_scale;
    
    return true;
}

bool mpu6050_read_accel(mpu6050_t *dev, float *ax, float *ay, float *az) {
    uint8_t buf[6];
    
    if (!read_bytes(dev, MPU6050_ACCEL_XOUT_H, buf, 6)) {
        return false;
    }
    
    int16_t raw_x = (buf[0] << 8) | buf[1];
    int16_t raw_y = (buf[2] << 8) | buf[3];
    int16_t raw_z = (buf[4] << 8) | buf[5];
    
    *ax = raw_x * dev->accel_scale;
    *ay = raw_y * dev->accel_scale;
    *az = raw_z * dev->accel_scale;
    
    return true;
}

bool mpu6050_read_gyro(mpu6050_t *dev, float *gx, float *gy, float *gz) {
    uint8_t buf[6];
    
    if (!read_bytes(dev, MPU6050_GYRO_XOUT_H, buf, 6)) {
        return false;
    }
    
    int16_t raw_x = (buf[0] << 8) | buf[1];
    int16_t raw_y = (buf[2] << 8) | buf[3];
    int16_t raw_z = (buf[4] << 8) | buf[5];
    
    *gx = raw_x * dev->gyro_scale;
    *gy = raw_y * dev->gyro_scale;
    *gz = raw_z * dev->gyro_scale;
    
    return true;
}

bool mpu6050_check(mpu6050_t *dev) {
    uint8_t who_am_i;
    
    if (!read_reg(dev, MPU6050_WHO_AM_I, &who_am_i)) {
        return false;
    }
    
    // MPU6050 should return 0x68
    return who_am_i == 0x68;
}
