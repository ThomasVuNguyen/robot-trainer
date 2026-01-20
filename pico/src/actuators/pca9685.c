/**
 * pca9685.c
 * 
 * PCA9685 16-channel PWM driver implementation.
 */

#include "pca9685.h"
#include "pico/stdlib.h"
#include <string.h>

// Internal oscillator frequency
#define PCA9685_OSC_FREQ 25000000

/**
 * Write a register value.
 */
static bool write_reg(pca9685_t *dev, uint8_t reg, uint8_t value) {
    uint8_t buf[2] = {reg, value};
    int ret = i2c_write_blocking(dev->i2c, dev->addr, buf, 2, false);
    return ret == 2;
}

/**
 * Read a register value.
 */
static bool read_reg(pca9685_t *dev, uint8_t reg, uint8_t *value) {
    int ret = i2c_write_blocking(dev->i2c, dev->addr, &reg, 1, true);
    if (ret != 1) return false;
    
    ret = i2c_read_blocking(dev->i2c, dev->addr, value, 1, false);
    return ret == 1;
}

bool pca9685_init(pca9685_t *dev, i2c_inst_t *i2c, uint8_t addr, uint16_t freq_hz) {
    dev->i2c = i2c;
    dev->addr = addr;
    dev->freq_hz = freq_hz;
    
    // Reset the device
    write_reg(dev, PCA9685_MODE1, PCA9685_MODE1_RESTART);
    sleep_ms(10);
    
    // Set to sleep mode to configure
    write_reg(dev, PCA9685_MODE1, PCA9685_MODE1_SLEEP);
    
    // Set PWM frequency
    if (!pca9685_set_freq(dev, freq_hz)) {
        return false;
    }
    
    // Wake up with auto-increment enabled
    write_reg(dev, PCA9685_MODE1, PCA9685_MODE1_AI);
    sleep_ms(5);
    
    // Enable restart
    uint8_t mode1;
    read_reg(dev, PCA9685_MODE1, &mode1);
    write_reg(dev, PCA9685_MODE1, mode1 | PCA9685_MODE1_RESTART);
    
    return true;
}

bool pca9685_set_freq(pca9685_t *dev, uint16_t freq_hz) {
    if (freq_hz < 24 || freq_hz > 1526) {
        return false;
    }
    
    dev->freq_hz = freq_hz;
    
    // Calculate prescale value
    // prescale = round(osc_freq / (4096 * freq)) - 1
    uint8_t prescale = (uint8_t)(PCA9685_OSC_FREQ / (4096.0f * freq_hz) - 0.5f);
    
    // Must be in sleep mode to set prescale
    uint8_t old_mode;
    read_reg(dev, PCA9685_MODE1, &old_mode);
    
    write_reg(dev, PCA9685_MODE1, (old_mode & ~PCA9685_MODE1_RESTART) | PCA9685_MODE1_SLEEP);
    write_reg(dev, PCA9685_PRESCALE, prescale);
    write_reg(dev, PCA9685_MODE1, old_mode);
    sleep_us(500);
    
    // Enable restart
    write_reg(dev, PCA9685_MODE1, old_mode | PCA9685_MODE1_RESTART);
    
    return true;
}

bool pca9685_set_pwm(pca9685_t *dev, uint8_t channel, uint16_t on, uint16_t off) {
    if (channel > 15) {
        return false;
    }
    
    uint8_t reg = PCA9685_LED0_ON_L + 4 * channel;
    uint8_t buf[5] = {
        reg,
        on & 0xFF,
        (on >> 8) & 0x0F,
        off & 0xFF,
        (off >> 8) & 0x0F
    };
    
    int ret = i2c_write_blocking(dev->i2c, dev->addr, buf, 5, false);
    return ret == 5;
}

bool pca9685_set_servo_angle(pca9685_t *dev, uint8_t channel, float angle,
                              uint16_t min_pulse, uint16_t max_pulse) {
    // Clamp angle to 0-180
    if (angle < 0) angle = 0;
    if (angle > 180) angle = 180;
    
    // Calculate pulse width
    float pulse_us = min_pulse + (angle / 180.0f) * (max_pulse - min_pulse);
    
    // Convert to PWM value (0-4095)
    // period_us = 1000000 / freq_hz
    float period_us = 1000000.0f / dev->freq_hz;
    uint16_t off = (uint16_t)((pulse_us / period_us) * 4096);
    
    if (off > 4095) off = 4095;
    
    return pca9685_set_pwm(dev, channel, 0, off);
}

bool pca9685_set_servo_normalized(pca9685_t *dev, uint8_t channel, float value,
                                   uint16_t min_pulse, uint16_t max_pulse) {
    // Clamp value to -1 to 1
    if (value < -1.0f) value = -1.0f;
    if (value > 1.0f) value = 1.0f;
    
    // Convert to 0-180 angle
    float angle = (value + 1.0f) * 90.0f;
    
    return pca9685_set_servo_angle(dev, channel, angle, min_pulse, max_pulse);
}

bool pca9685_all_off(pca9685_t *dev) {
    uint8_t buf[5] = {
        PCA9685_ALL_LED_OFF,
        0x00,
        0x00,
        0x00,
        0x10  // Full off bit
    };
    
    int ret = i2c_write_blocking(dev->i2c, dev->addr, buf, 5, false);
    return ret == 5;
}

bool pca9685_sleep(pca9685_t *dev) {
    uint8_t mode1;
    if (!read_reg(dev, PCA9685_MODE1, &mode1)) {
        return false;
    }
    return write_reg(dev, PCA9685_MODE1, mode1 | PCA9685_MODE1_SLEEP);
}

bool pca9685_wake(pca9685_t *dev) {
    uint8_t mode1;
    if (!read_reg(dev, PCA9685_MODE1, &mode1)) {
        return false;
    }
    mode1 &= ~PCA9685_MODE1_SLEEP;
    if (!write_reg(dev, PCA9685_MODE1, mode1)) {
        return false;
    }
    sleep_us(500);
    return write_reg(dev, PCA9685_MODE1, mode1 | PCA9685_MODE1_RESTART);
}
