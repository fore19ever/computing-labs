#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "wheel.h"

int main(void) {
    Wheel w = {.previous = 65534};
    Tuning cfg = {.mm_per_tick = 0.25, .kp = .005, .ki = .02};
    assert(fabs(step(&w, cfg, 2, 100, .01)) < 1e-9);
    assert(w.distance_mm == 1);
    step(&w, cfg, 65534, -100, .01);
    assert(w.distance_mm == 0);
    assert(step(&w, cfg, 65534, 10000, .01) == 1);
    assert(w.integral == 0);

    double position = 0, speed = 0;
    w = (Wheel){0};
    for (int i = 0; i < 500; i++) {
        uint16_t count = (uint16_t)lround(position / cfg.mm_per_tick);
        double duty = step(&w, cfg, count, 120, .01);
        speed += .1 * (300 * duty - speed);
        position += speed * .01;
    }
    printf("speed %.2f mm/s, distance %.2f mm\n", speed, w.distance_mm);
    assert(fabs(speed - 120) < 5);
    return 0;
}
