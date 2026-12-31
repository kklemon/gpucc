#!/bin/sh
set -eu
# A leaf needs neither a frame reservation nor a boundary store, even when
# a dynamic allocation was parsed and discarded in an unevaluated expression.
for symbol in plain_leaf unevaluated_leaf; do
    asm=$(objdump -d --disassemble="$symbol" "$1")
    echo "$asm" | grep -q "<$symbol>:"
    if echo "$asm" | grep -Eq 'sub[[:space:]]+\$0x[1-9a-f][0-9a-f]*,%rsp|mov[[:space:]]+%rsp,-'; then
        echo "unexpected stack allocation in $symbol" >&2
        exit 1
    fi
done

# A fixed-size local array needs its own frame, but no saved dynamic base.
asm=$(objdump -d --disassemble=fixed_buffer "$1")
echo "$asm" | grep -q '<fixed_buffer>:'
if echo "$asm" | grep -E 'mov[[:space:]]+%rsp,' | grep -qv '%rsp,%rbp'; then
    echo 'unexpected dynamic-base initialization in fixed_buffer' >&2
    exit 1
fi
