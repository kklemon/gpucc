"""C99 language, library and Apple SDK probes for the Darwin target."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
darwin = sys.platform == "darwin"
native = darwin and platform.machine() == "arm64"
target = "--target=arm64-darwin"
c99_headers = """assert complex ctype errno fenv float inttypes iso646 limits locale math
setjmp signal stdarg stdbool stddef stdint stdio stdlib string tgmath time wchar wctype""".split()
sdk_headers = """stdatomic stdalign stdnoreturn pthread unistd sys/types sys/stat sys/time sys/mman
sys/socket fcntl netinet/in arpa/inet dirent dlfcn sys/param sys/sysctl sys/event sys/uio sys/wait
poll spawn regex glob sys/mount sys/resource sys/utsname sys/xattr mach/mach mach/mach_time
mach-o/loader dispatch/dispatch CoreFoundation/CoreFoundation CoreGraphics/CoreGraphics
CoreAudio/CoreAudio AudioToolbox/AudioToolbox Security/Security IOKit/IOKitLib
Accelerate/Accelerate CoreVideo/CoreVideo CoreMedia/CoreMedia os/log""".split()

cases = {
    "dialect": (r"""
#if __STDC_VERSION__ != 199901L || !defined(__STRICT_ANSI__)
#error expected ISO C99 preprocessing
#endif
static const short delta = -5;
static const int adjustment = 12 + delta;
static int add(int x) { return x + adjustment; }
static inline int calc(int n, int a[restrict static 3]) {
    typedef int Value, *Pointer, Row[3], (*Op)(int);
    struct Point { int x, y; };
    typedef struct Point Point, *PointPtr;
    typedef Value *Other;
    Row r = { [2] = n, [0] = a[0] };
    Point p = { .y = a[2], .x = r[0] };
    PointPtr q = &p;
    Op op = add;
    Pointer orig = &q->x;
    Other v = orig;
    Value total = 0;
    for (int i = 0; i < 3; i++) total += r[i];
    { typedef unsigned Value, *Ptr; Value x = 2; Ptr p = &x; total += *p; }
    return op(total) + *v + q->y;
}
int main(void) {
    int values[3] = { 5, 6, 7 };
    return calc(3,values) != 29;
}
""", []),
    "matrix": (r"""
int sample(int n,int m,int a[*][*]);
int sample(int n,int m,int a[n][m]) {
    int last = m-1;
    m = 1;
    return sizeof a[0] + a[n-1][last] + *(*(a+1)+2);
}
int padded(int n, int m, int a[n][2*(m+1)]) {
    int col = 2*m+1;
    m = 0;
    return a[n-1][col] + sizeof a[0];
}
int check(int n, int m) {
    typedef int Row[m], Extra[m + 1], *Pointer, Small[2], Third[(m+2)*2];
    int d[n][2*(m+1)], e[2][m+n];
    d[n-1][2*m+1] = 35;
    e[1][m+n-1] = 91;
    if (padded(n,m,d) != 35+8*(m+1)) return 9;
    int a[n][m];
    int b[n][4];
    int c[3][m];
    for (int i=0; i<n; ++i) {
        b[i][2] = i;
        for (int j=0; j<m; ++j) a[i][j] = 100*i+j;
    }
    c[2][m-1] = 37;
    int last = m-1;
    int s = sample(n,m,a);
    if (s != 4*m + 100*(n-1) + last + 102) return 1;
    if (sizeof a != 4*n*m || sizeof a[1] != 4*m || sizeof b != 16*n) return 2;
    m = 1;
    Row row;
    Extra extra;
    Third third;
    Small pair = {2,3};
    Pointer ptr = &pair[1];
    extra[last+1] = 47;
    third[2*(last+3)-1] = 19;
    if (sizeof extra!=4*(last+2) || sizeof(Third)!=8*(last+3) || *ptr!=3 ||
        extra[last+1]!=47 || third[2*(last+3)-1]!=19) return 10;
    if (d[n-1][2*last+3]!=35 || sizeof d!=8*n*(last+2) ||
        sizeof e!=8*(last+1+n) || e[1][last+n]!=91) return 11;
    row[last] = 33;
    if (sizeof(Row) != 4*(last+1) || sizeof row != sizeof(Row) || row[last] != 33) return 7;
    switch (n) case 0: return 8;
    if (a[n-1][last] != 100*(n-1)+last || c[2][last] != 37 || b[n-1][2] != n-1) return 3;
    return 0;
}
int main(void) {
    int a[3][4] = {[2][3] = 23, [0][1] = 1, 2, [1] = {[2]=12,13}};
    if (a[2][3]!=23 || a[0][2]!=2 || a[1][2]!=12 || a[1][3]!=13 || a[0][3]) return 4;
    if (sample(3,4,a) != 16+23+12) return 5;
    for (int n=2; n<23; ++n)
        for (int m=3; m<110; ++m)
            if (check(n,m)) return 6;
    return 0;
}
""", []),
    "complex99": (r"""
double _Complex square(double _Complex z) { return z*z; }
int main(void) { return square(3.0) != 9.0; }
""", []),
    "libc": (r"""
#include <assert.h>
#include <ctype.h>
#include <inttypes.h>
#include <iso646.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int sum(int n, ...) {
    va_list ap, copy;
    va_start(ap,n);
    va_copy(copy,ap);
    int s = 0;
    for (int i = 0; i < n; ++i) s += va_arg(copy,int);
    va_end(copy);
    va_end(ap);
    return s;
}
int main(void) {
    char s[32];
    int64_t x = strtoll("1099511627776", NULL, 10);
    bool ok = isdigit('1') and (CHAR_BIT == 8);
    assert(ok);
    snprintf(s,sizeof s,"%" PRId64,x+sum(3,4,5,6));
    puts(s);
    return strcmp(s,"1099511627791") != 0;
}
""", []),
    "math99": (r"""
#include <tgmath.h>
#include <stdio.h>
static int count;
static float next(void) { count++; return 9.0f; }
int main(void) {
    float v = sqrt(next());
    float _Complex z = 3.0f + 4.0f * I;
    double _Complex w = sqrt(-4.0 + 0.0 * I);
    int e;
    double f = frexp(8.0,&e);
    int n = sizeof(sqrt(4.0f)) + sizeof(sqrt(4)) + sizeof(pow(2.0f,2));
    int m = sizeof(fmax(1.0f,2.0f)) + sizeof(conj(z)) + sizeof(creal(z));
    printf("%d %d %d %d %d %d\n",count,(int)v,(int)fabs(z),(int)cimag(w),n,m);
    return count != 1 || v != 3 || fabs(z) != 5 || cimag(w) != 2 ||
           n != 20 || m != 16 || e != 4 || f != 0.5 ||
           pow(2.0f,5) != 32 || fma(2.0f,3.0f,4.0f) != 10;
}
""", []),
    "foundation": (r"""
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
int main(void) {
    CFStringRef s = CFStringCreateWithCString(kCFAllocatorDefault,"gpucc",kCFStringEncodingUTF8);
    if (!s) return 1;
    CFIndex n = CFStringGetLength(s);
    CFRange range = CFRangeMake(1,3);
    CFStringRef t = CFStringCreateWithSubstring(NULL,s,range);
    char buf[16];
    if (!CFStringGetCString(t,buf,sizeof buf,kCFStringEncodingUTF8)) return 2;
    printf("%ld %s\n",n,buf);
    CFRelease(t);
    CFRelease(s);
    return n != 5 || buf[0] != 'p' || buf[2] != 'c';
}
""", ["-framework","CoreFoundation"]),
    "geometry": (r"""
#include <CoreGraphics/CoreGraphics.h>
#include <stdio.h>
int main(void) {
    CGRect a = CGRectMake(2,3,10,20);
    CGRect b = CGRectInset(a,2,4);
    CGPoint p = CGPointMake(5,8);
    printf("%.1f %.1f\n",b.size.width,b.size.height);
    return !CGRectContainsPoint(b,p) || b.size.height != 12;
}
""", ["-framework","CoreGraphics"]),
    "os_log": (r"""
#include <os/log.h>
#include <stdio.h>
#if !__has_builtin(__builtin_os_log_format) || !__has_builtin(__builtin_os_log_format_buffer_size)
#error missing log formatting support
#endif
#if __has_builtin(__gpucc_not_a_builtin)
#error unexpected builtin
#endif
int main(void) {
    os_log_t log = os_log_create("org.gpucc.test", "api");
    if (!log) return 1;
    volatile int enabled = os_log_type_enabled(log, OS_LOG_TYPE_DEFAULT);
    if (enabled!=0 && enabled!=1) return 2;
    unsigned char data[64];
    unsigned long n = __builtin_os_log_format_buffer_size("100%%");
    if (n != 2 || __builtin_os_log_format(data, "100%%") != data) return 3;
    for (unsigned i=0; i<n; ++i) printf("%02x",data[i]);
    int x = -42;
    unsigned long y = 0x123456789abcdef0UL;
    n = __builtin_os_log_format_buffer_size("%{private}d %{public}lu %x",x++,y,7u);
    if (x != -42 || n!=24) return 4;
    if (__builtin_os_log_format(data, "%{private}d %{public}lu %x",x++,y,7u) != data) return 5;
    if (x != -41) return 6;
    for (unsigned i=0; i<n; ++i) printf("%02x",data[i]);
    return 0;
}
""", []),
    "accelerate": (r"""
#include <Accelerate/Accelerate.h>
int main(void) {
    float x[4] = { 1, -2, 3, -4 }, y[4] = { 3, 4, 5, 6 }, sum[4];
    vDSP_vadd(x, 1, y, 1, sum, 1, 4);
    float dot = 0;
    vDSP_dotpr(x, 1, y, 1, &dot, 4);
    return dot != -14 || sum[0]!=4 || sum[1]!=2 || sum[2]!=8 || sum[3]!=2;
}
""", ["-framework","Accelerate"]),
    "corevideo": (r"""
#include <CoreVideo/CoreVideo.h>
int main(void) {
    uint64_t t = CVGetCurrentHostTime();
    double hz = CVGetHostClockFrequency();
    return t == 0 || hz <= 0 || CVGetCurrentHostTime() < t;
}
""", ["-framework","CoreVideo"]),
    "coremedia": (r"""
#include <CoreMedia/CoreMedia.h>
int main(void) {
    CMTime a = CMTimeMake(3,4), b = CMTimeMake(1,2);
    CMTime c = CMTimeAdd(a,b);
    return CMTimeCompare(c,a) <= 0 || CMTimeGetSeconds(c) != 1.25;
}
""", ["-framework","CoreMedia"]),
    "system": (r"""
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <dispatch/dispatch.h>
#include <sys/stat.h>
#include <pthread.h>
#include <stdio.h>
static void *worker(void *ctx) { *(int *)ctx = 17; return ctx; }
int main(void) {
    struct stat s;
    mach_timebase_info_data_t info;
    if (mach_timebase_info(&info) || !info.denom || !mach_absolute_time()) return 1;
    if (!mach_task_self() || stat(".", &s) || !S_ISDIR(s.st_mode)) return 2;
    pthread_t thread;
    int n = 0;
    if (pthread_create(&thread,NULL,worker,&n)) return 3;
    void *out = NULL;
    if (pthread_join(thread,&out) || out != &n || n != 17) return 4;
    dispatch_semaphore_t sem = dispatch_semaphore_create(1);
    if (dispatch_semaphore_wait(sem,DISPATCH_TIME_NOW)) return 5;
    dispatch_semaphore_signal(sem);
    dispatch_release(sem);
    printf("%d\n",n);
    return 0;
}
""", ["-pthread"]),
}


def generic_math():
    # Keep the list independent of the compiler header so a missing macro
    # fails even if the underlying double function would still link.
    both = """acos asin atan acosh asinh atanh cos sin tan cosh sinh tanh exp log sqrt fabs
              pow carg cimag conj cproj creal""".split()
    real = """cbrt ceil erf erfc exp2 expm1 floor ilogb lgamma llrint llround log10 log1p log2
              logb lrint lround nearbyint rint round tgamma trunc frexp ldexp scalbn scalbln
              nexttoward atan2 copysign fdim fmax fmin fmod hypot nextafter remainder remquo fma""".split()
    binary = set("pow nexttoward atan2 copysign fdim fmax fmin fmod hypot nextafter remainder".split())
    args = dict(frexp="x,&expo", remquo="x,x,&expo", ldexp="x,2", scalbn="x,2", scalbln="x,2", fma="x,x,x")
    source = ['#include <tgmath.h>', '#include <stdio.h>']
    types = ["int","float","double","float _Complex","double _Complex"]
    for i, t in enumerate(types):
        source.append(f"static void test{i}(void) {{ int expo; {t} x=1;")
        for fn in both + ([] if "_Complex" in t else real):
            call = fn+"("+args.get(fn,"x,x" if fn in binary else "x")+")"
            source.append(f'printf("{fn} %lu %.6f\\n",sizeof({call}),(double)({call}));')
        source.append("}")
    source.append("int main(void) {"+"".join(f"test{i}();" for i in range(len(types)))+"return 0;}")
    return "\n".join(source)+"\n"


cases["generic_math"] = (generic_math(), [])


def command(*args):
    result = subprocess.run(args, cwd=root, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise AssertionError((args[:10],result.returncode,result.stdout[-500:],result.stderr[-650:]))
    return result.stdout


def build(mode, std, names):
    args = [target, "-std="+std, "-c", *mode, *names]
    paths = [root / Path(name).with_suffix(".o") for name in names]
    command(exe, "--cpu", *args)
    ref = [p.read_bytes() for p in paths]
    text = command(exe, "--check", *args)
    assert ref == [p.read_bytes() for p in paths]
    stats = dict(x.split("=",1) for x in text.split() if "=" in x)
    if darwin:
        assert stats["gpu_parsed"] == stats["functions"]
        assert int(stats["gpu_macho_objects"]) == len(names)
        assert int(stats["gpu_macho_bytes"]) == sum(map(len,ref))
    return stats


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for mode in ([], ["--native-pp"]):
        pp = "native" if mode else "clang"
        if darwin:
            for headers, std in [(c99_headers,"c99"), (sdk_headers,"gnu17")]:
                names = []
                for h in headers:
                    name = "header_"+h.replace("/","_")+".c"
                    (root / name).write_text("#include <"+h+".h>\nint f(void){return 0;}\n")
                    names.append(name)
                stats = build(mode,std,names)
                print(pp, std, len(names), "headers,", stats["gpu_parsed"], "functions")
        for name, (source, libs) in cases.items():
            if not darwin and name not in ("dialect","matrix","complex99"):
                continue
            std = "c99" if name in ("dialect","matrix","complex99","libc","math99","generic_math") else "gnu17"
            (root / (name+".c")).write_text(source)
            stats = build(mode,std,[name+".c"])
            if native:
                command("clang","-target","arm64-apple-macos11","-std="+std,name+".c",*libs,"-o","ref")
                command("clang",name+".o",*libs,"-o","test")
                actual = command(root/"test")
                assert actual == command(root/"ref")
                if name == "generic_math":
                    assert len(actual.splitlines()) == 224
            print(pp, name, stats["gpu_parsed"], "GPU functions")
