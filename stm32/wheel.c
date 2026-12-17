#include "wheel.h"
#include <math.h>

double step(Wheel *w, Tuning cfg, uint16_t counter, double target_mm_s, double dt) {
    if (!(dt > 0) || !(cfg.mm_per_tick > 0)) return 0;
    int32_t ticks = (uint16_t)(counter - w->previous);
    if (ticks >= 32768) ticks -= 65536;
    w->previous = counter;
    double travel = ticks * cfg.mm_per_tick;
    w->distance_mm += travel;
    double error = target_mm_s - travel / dt;
    double candidate = w->integral + cfg.ki * error * dt;
    double output = cfg.kp * error + candidate;
    // Freeze integration when it would drive the output further into saturation.
    if (fabs(output) <= 1 || error * output < 0) w->integral = candidate;
    return fmax(-1, fmin(1, output));
}
