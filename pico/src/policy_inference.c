/**
 * policy_inference.c
 * 
 * Neural network inference for robot control.
 * Generated: 2026-01-20T00:14:10.259313
 */

#include <math.h>
#include "policy_weights.h"

// ReLU activation
static inline float relu(float x) {
    return x > 0 ? x : 0;
}

// Tanh activation (for output layer)
static inline float tanh_approx(float x) {
    // Fast tanh approximation
    if (x < -3) return -1;
    if (x > 3) return 1;
    float x2 = x * x;
    return x * (27 + x2) / (27 + 9 * x2);
}

// Temporary buffers for intermediate results
static float buffer_a[32];
static float buffer_b[32];

/**
 * Run forward pass of the policy network.
 * 
 * @param obs Input observations [12]
 * @param actions Output actions [6]
 */
void policy_forward(const float* obs, float* actions) {
    float* input = (float*)obs;
    float* output = buffer_a;
    float* temp;

    // Layer 0 (ReLU)
    for (int j = 0; j < 32; j++) {
        float sum = 0;
        for (int k = 0; k < 12; k++) {
            sum += input[k] * policy_layer0_weights[j * 12 + k];
        }
        sum += policy_layer0_bias[j];
        output[j] = relu(sum);
    }

    // Swap buffers
    temp = input;
    input = output;
    output = (output == buffer_a) ? buffer_b : buffer_a;

    // Layer 1 (ReLU)
    for (int j = 0; j < 32; j++) {
        float sum = 0;
        for (int k = 0; k < 32; k++) {
            sum += input[k] * policy_layer1_weights[j * 32 + k];
        }
        sum += policy_layer1_bias[j];
        output[j] = relu(sum);
    }

    // Swap buffers
    temp = input;
    input = output;
    output = (output == buffer_a) ? buffer_b : buffer_a;

    // Output layer (with tanh)
    output = actions;
    for (int j = 0; j < 6; j++) {
        float sum = 0;
        for (int k = 0; k < 32; k++) {
            sum += input[k] * policy_layer2_weights[j * 32 + k];
        }
        sum += policy_layer2_bias[j];
        output[j] = tanh_approx(sum);
    }

}

/**
 * Get input dimension of the model.
 */
int policy_get_input_dim(void) {
    return 12;
}

/**
 * Get output dimension of the model.
 */
int policy_get_output_dim(void) {
    return 6;
}