#pragma once
#include <stdint.h>

typedef struct {
    uint16_t previous;
    double integral;
    double distance_mm;
} Wheel;

typedef struct {
    double mm_per_tick, kp, ki;
} Tuning;

// Sample often enough that the encoder moves fewer than 32768 ticks per call.
double step(Wheel *w, Tuning cfg, uint16_t counter, double target_mm_s, double dt);
