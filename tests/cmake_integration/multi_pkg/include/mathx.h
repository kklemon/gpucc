#ifndef MATHX_H
#define MATHX_H

#define MATHX_API __attribute__((visibility("default")))

MATHX_API int mathx_ctor_ready(void);
MATHX_API int mathx_eval(int x);
MATHX_API double mathx_hypot_scaled(double a, double b);

#endif
