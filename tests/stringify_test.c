#include <stdio.h>
#include <string.h>

#define MAJ 1
#define MIN 5
#define REL 6
#define LIB MAJ.MIN.REL
#define QUOTE(s) #s
#define EXPAND_QUOTE(s) QUOTE(s)
#define STR EXPAND_QUOTE(LIB)
#define DIRECT QUOTE(LIB)

#define ZSTD_VERSION_MAJOR 1
#define ZSTD_VERSION_MINOR 5
#define ZSTD_VERSION_RELEASE 6
#define ZSTD_LIB_VERSION ZSTD_VERSION_MAJOR.ZSTD_VERSION_MINOR.ZSTD_VERSION_RELEASE
#define ZSTD_QUOTE(str) #str
#define ZSTD_EXPAND_AND_QUOTE(str) ZSTD_QUOTE(str)
#define ZSTD_VERSION_STRING ZSTD_EXPAND_AND_QUOTE(ZSTD_LIB_VERSION)

#define LIB2 MAJ . MIN
#define COMMENTED MAJ/**/MIN
#define EMPTY
#define PLUS +
#define CALL(f) f(2)
#define F(x) x+1
#define G F
#define PASTE(a, b) a ## b
#define EXPAND_PASTE(a, b) PASTE(a, b)

static int failures;

static void check(const char *name, const char *actual, const char *expected) {
    if (strcmp(actual, expected) != 0) {
        printf("FAIL: %s: got [%s], expected [%s]\n", name, actual, expected);
        failures++;
    }
}

int main(void) {
    const char *a = STR;
    const char *b = DIRECT;
    check("expanded version", a, "1.5.6");
    check("direct macro name", b, "LIB");
    check("direct version tokens", QUOTE(MAJ.MIN.REL), "MAJ.MIN.REL");
    check("zstd version", ZSTD_VERSION_STRING, "1.5.6");
    check("body whitespace", EXPAND_QUOTE(LIB2), "1 . 5");
    check("comment whitespace", EXPAND_QUOTE(COMMENTED), "1 5");
    check("argument whitespace", QUOTE(a   b), "a b");
    check("mixed whitespace", EXPAND_QUOTE(MAJ   EMPTY   MIN), "1 5");
    check("empty between tokens", EXPAND_QUOTE(MAJ.EMPTY.MIN), "1..5");
    check("empty argument", EXPAND_QUOTE(EMPTY), "");
    check("paste", EXPAND_QUOTE(EXPAND_PASTE(MAJ, MIN)), "15");
    check("quotes and backslashes", QUOTE("a\"b\\c"), "\"a\\\"b\\\\c\"");
    check("expanded call", EXPAND_QUOTE(CALL(G)), "2+1");
    if (1 PLUS+2 != 3) {
        printf("FAIL: adjacent plus tokens\n");
        failures++;
    }
    if (CALL(F) != 3 || CALL(G) != 3) {
        printf("FAIL: function-like macro rescan\n");
        failures++;
    }
    return failures;
}
