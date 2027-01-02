#ifndef INTERP_H
#define INTERP_H
struct Ops {
    const char *name;
    int (*op1)(int);
    int (*op2)(int);
};
const struct Ops *get_ops(void);
const char *get_tag(int idx);
int hookable(void);
int call_both(void);
#endif
