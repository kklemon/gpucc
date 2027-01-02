// __builtin_object_size(array, 1) was always "unknown" (~0UL). strtomem_pad() of Linux, like copy_pad() here,
// then filled memory far behind the array with the pad character.
int printf(const char *, ...);
void *memcpy(void *, const void *, unsigned long);
void *memset(void *, int, unsigned long);

struct super { int a; char label[16]; char uuid[8]; int z; };

/* strtomem_pad() of Linux, which writes dest_len bytes */
#define copy_pad(dest, src, len) do {                                        \
    const unsigned long dest_len = __builtin_object_size(dest, 1);           \
    unsigned long n = (len) < dest_len ? (len) : dest_len;                   \
    memcpy(dest, src, n);                                                    \
    if (dest_len <= 64 && dest_len > n) memset(dest + n, 0, dest_len - n);   \
    written = dest_len;                                                      \
} while (0)

int main(void) {
    static struct super s;
    char buf[64];
    unsigned long written = 0;
    memset(&s, 'x', sizeof(s));
    copy_pad(s.label, "disk", 4);
    int ok = written == 16 && s.label[3] == 'k' && s.label[4] == 0 && s.label[15] == 0 && s.uuid[0] == 'x';
    ok &= __builtin_object_size(buf, 1) == 64 && __builtin_object_size(s.uuid, 1) == 8 && __builtin_object_size("abc", 1) == 4;
    printf("%lu %lu %lu %d\n", written, (unsigned long)__builtin_object_size(buf, 1), (unsigned long)__builtin_object_size(s.uuid, 1), ok);
    return !ok;
}
