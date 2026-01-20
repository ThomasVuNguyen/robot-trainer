/**
 * pca9685.h
 * 
 * PCA9685 16-channel PWM driver for servo control.
 * Works with Adafruit 16-Channel Servo HAT.
 */

#ifndef PCA9685_H
#define PCA9685_H

#include <stdint.h>
#include <stdbool.h>
#include "hardware/i2c.h"

// Default I2C address
#define PCA9685_DEFAULT_ADDR 0x40

// Registers
#define PCA9685_MODE1       0x00
#define PCA9685_MODE2       0x01
#define PCA9685_PRESCALE    0xFE
#define PCA9685_LED0_ON_L   0x06
#define PCA9685_LED0_ON_H   0x07
#define PCA9685_LED0_OFF_L  0x08
#define PCA9685_LED0_OFF_H  0x09
#define PCA9685_ALL_LED_ON  0xFA
#define PCA9685_ALL_LED_OFF 0xFC

// Mode1 bits
#define PCA9685_MODE1_RESTART 0x80
#define PCA9685_MODE1_SLEEP   0x10
#define PCA9685_MODE1_AI      0x20  // Auto-increment

// PWM frequency for servos (typically 50Hz)
#define PCA9685_SERVO_FREQ_HZ 50

/**
 * PCA9685 device handle.
 */
typedef struct {
    i2c_inst_t *i2c;
    uint8_t addr;
    uint16_t freq_hz;
} pca9685_t;

/**
 * Initialize the PCA9685 driver.
 * 
 * @param dev Device handle to initialize
 * @param i2c I2C instance (i2c0 or i2c1)
 * @param addr I2C address (default 0x40)
 * @param freq_hz PWM frequency in Hz
 * @return true on success
 */
bool pca9685_init(pca9685_t *dev, i2c_inst_t *i2c, uint8_t addr, uint16_t freq_hz);

/**
 * Set PWM frequency.
 * 
 * @param dev Device handle
 * @param freq_hz Frequency in Hz (24-1526)
 * @return true on success
 */
bool pca9685_set_freq(pca9685_t *dev, uint16_t freq_hz);

/**
 * Set raw PWM value for a channel.
 * 
 * @param dev Device handle
 * @param channel Channel number (0-15)
 * @param on On time (0-4095)
 * @param off Off time (0-4095)
 * @return true on success
 */
bool pca9685_set_pwm(pca9685_t *dev, uint8_t channel, uint16_t on, uint16_t off);

/**
 * Set servo position by angle.
 * 
 * @param dev Device handle
 * @param channel Channel number (0-15)
 * @param angle Angle in degrees (0-180)
 * @param min_pulse Minimum pulse width in microseconds (default 500)
 * @param max_pulse Maximum pulse width in microseconds (default 2500)
 * @return true on success
 */
bool pca9685_set_servo_angle(pca9685_t *dev, uint8_t channel, float angle,
                              uint16_t min_pulse, uint16_t max_pulse);

/**
 * Set servo position from normalized value.
 * 
 * @param dev Device handle
 * @param channel Channel number (0-15)
 * @param value Normalized value (-1.0 to 1.0)
 * @param min_pulse Minimum pulse width in microseconds
 * @param max_pulse Maximum pulse width in microseconds
 * @return true on success
 */
bool pca9685_set_servo_normalized(pca9685_t *dev, uint8_t channel, float value,
                                   uint16_t min_pulse, uint16_t max_pulse);

/**
 * Turn off all channels.
 * 
 * @param dev Device handle
 * @return true on success
 */
bool pca9685_all_off(pca9685_t *dev);

/**
 * Put the device to sleep (low power mode).
 * 
 * @param dev Device handle
 * @return true on success
 */
bool pca9685_sleep(pca9685_t *dev);

/**
 * Wake the device from sleep.
 * 
 * @param dev Device handle
 * @return true on success
 */
bool pca9685_wake(pca9685_t *dev);

#endif // PCA9685_H
