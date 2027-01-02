#ifndef PYQED_SHORT_RANGE_BOYS_H
#define PYQED_SHORT_RANGE_BOYS_H

#include <math.h>

static inline void pyqed_short_range_boys(int max_order, double value, double width, double* out) {
    // Positive moments integral_{1-width}^1 t^(2m) exp(-value*t*t) dt.
    // Retaining width separately avoids losing a very narrow interval to rounding.
    static const double nodes[8] = {
        .095012509837637440, .28160355077925891, .45801677765722737,
        .61787624440264377, .75540440835500303, .86563120238783176,
        .94457502307323258, .98940093499164994};
    static const double weights[8] = {
        .18945061045506850, .18260341504492359, .16915651939500265,
        .14959598881657673, .12462897125553399, .09515851168249272,
        .06225352393864782, .02715245941175390};
    for (int m = 0; m <= max_order; ++m) out[m] = 0.0;
    const double lower = 1.0 - width;
    if (value > max_order + 1.0 && width * sqrt(value) > 0.1) {
        const double root = sqrt(value);
        out[0] = 0.5 * sqrt(3.14159265358979323846 / value)
            * (erfc(lower * root) - erfc(root));
        // Integration by parts is stable upwards when T exceeds the order.
        if (max_order) {
            double boundary = lower * exp(-value * lower * lower);
            const double upper = exp(-value);
            for (int m = 1; m <= max_order; ++m) {
                out[m] = ((2 * m - 1) * out[m-1] + boundary - upper) / (2 * value);
                boundary *= lower * lower;
            }
        }
        return;
    }
    double length = width;
    if (value > 0.0) {
        // The omitted positive gamma tail is far below double precision for
        // the supported angular orders, even relative to the retained tail.
        const double end_argument = fmax(value * lower * lower,
                                        (double)max_order)
            + 80.0 + 4.0 * max_order;
        if (value > end_argument) {
            length = sqrt(end_argument / value) - lower;
        }
    }
    // Bound both exponential variation and high-order polynomial variation
    // on each panel. Ionic Hermite integrals can request higher orders than GDF.
    const int angular_panels = 1 + max_order / 16;
    const int panels = (int)fmax(angular_panels, ceil(value * length * (2.0 * lower + length) / 8.0));
    const double half = length / (2.0 * panels);
    for (int panel = 0; panel < panels; ++panel) {
        const double center = lower + (2.0 * panel + 1.0) * half;
        for (int node = 0; node < 8; ++node) {
            for (int sign = -1; sign <= 1; sign += 2) {
                const double t = center + sign * half * nodes[node];
                const double t2 = t * t;
                double term = half * weights[node] * exp(-value * t2);
                for (int m = 0; m <= max_order; ++m) {
                    out[m] += term;
                    term *= t2;
                }
            }
        }
    }
}

#endif
