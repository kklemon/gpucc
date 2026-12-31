"""Build the unmodified Lua 5.4.7 interpreter and bytecode compiler on Apple Silicon."""
from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
if len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_lua.py GPUCC LUA_SOURCE_DIR [--native-pp]")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
if (root / "src" / "lua.c").is_file():
    root /= "src"

modules = """lapi lauxlib lbaselib lcode lcorolib lctype ldblib ldebug ldo ldump lfunc
             lgc linit liolib llex lmathlib lmem loadlib lobject lopcodes loslib lparser
             lstate lstring lstrlib ltable ltablib ltm lua luac lundump lutf8lib lvm lzio""".split()
sources = [root / (name+".c") for name in modules]
target = "--target=arm64-darwin"

# Run only the fixture below. Disable startup files and user module paths.
env = {key: val for key, val in os.environ.items() if not key.startswith("LUA")}


def run(*argv, cwd, timeout=90):
    return subprocess.check_output(argv, cwd=cwd, env=env, timeout=timeout)


def compile_checked(work, files, *opts):
    run(cc, target, *pp, "--cpu", *opts, *files, cwd=work)
    outputs = [work / (f.stem+".o") for f in files]
    expected = [obj.read_bytes() for obj in outputs]
    report = run(cc, target, *pp, "--check", *opts, *files, cwd=work).decode()
    print(report, end="", flush=True)
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    if pp:
        assert stats["pp"] == "native" and int(stats["pp_candidates"]) > 0
    assert int(stats["units"]) == len(files)
    if files == sources:
        record_coverage(stats)
    assert stats["functions"] == stats["gpu_parsed"] and int(stats["functions"]) > 0
    assert int(stats["gpu_parallel_blocks"]) >= 75
    assert 0 < int(stats["gpu_parallel_tokens"]) <= int(stats["gpu_parse_tokens"])
    assert [obj.read_bytes() for obj in outputs] == expected
    mixed = run(cc, target, *pp, "--check", "--arm-gpu-limit", "256", *opts, *files, cwd=work).decode()
    share = dict(x.split("=", 1) for x in mixed.split() if "=" in x)
    assert share["gpu_parallel_blocks"] == share["gpu_parallel_tokens"] == "0"
    assert 0 < int(share["gpu_parse_tokens"]) < int(share["definition_tokens"])
    for obj, want in zip(outputs, expected):
        assert obj.read_bytes() == want, obj


def link(work, main, name):
    objects = [module+".o" for module in modules if module == main or module not in ("lua", "luac")]
    run("clang", *objects, "-o", name, cwd=work)
    return work / name


fixture = r"""
local t={}
for i=1,2000 do t[i]= (i*i+14*i)%239 end
table.sort(t)
for i=2,#t do assert(t[i]>=t[i-1]) end
local v=0
for i=1,#t do v=((v ~ t[i])*1234567)&0xffffff end
local function fib(n) if n<2 then return n end return fib(n-1)+fib(n-2) end
local f=assert(load(string.dump(function(x) return x*x+3 end)))
assert(f(7)==52)
assert(fib(21)==10946)
local z=assert(load("return function(n) return n*3+1 end"))()
assert(z(4)==13)
local x=setmetatable({x=7},{__index=function(_,k) return #k end})
assert(x.x==7 and x.test==4)
local sum=0
for n in coroutine.wrap(function() for i=1,101 do coroutine.yield(i) end end) do sum=sum+n end
assert(sum==5151)
local ok,msg=pcall(function() error("expected failure") end)
assert(not ok and string.match(msg,"expected failure"))
local u=utf8.char(97,0x3c0,0x1f310)
assert(utf8.len(u)==3 and utf8.codepoint(u,4)==0x1f310)
assert(string.unpack(">I4",string.pack(">I4",0x12345678))==0x12345678)
assert(math.floor(math.sqrt(144))==12 and tonumber("  ff ",16)==255)
local file=assert(io.tmpfile())
file:write("a\n","b\n")
file:seek("set")
assert(file:read("l")=="a" and file:read("l")=="b")
file:close()
collectgarbage()
print(_VERSION,v,sum,string.format("%x",v),u)
local closes=0
local mt={__close=function(self, err) closes=closes+1 end}
do local c <close> = setmetatable({},mt) end
assert(closes==1)
local function add(...) local n=0 for _,i in ipairs({...}) do n=n+i end return n end
assert(add(3,4,5,6,7,8)==33)
assert(math.huge>math.maxinteger and 1/math.huge==0)
local function tail(n,a) if n==0 then return a end return tail(n-1,a+n) end
assert(tail(2000,0)==2001000)
local names={}
for i=1,10000 do names["index"..i]=i*i end
collectgarbage("collect")
for i=1,10000 do assert(names["index"..i]==i*i) end
local i=math.maxinteger
assert(i+1==math.mininteger and (-11)//4==-3 and (-11)%4==1)
local g=assert(load("return (1024 >> 7) | 3"))
assert(g()==11)
local matches=0
for name,value in string.gmatch("test=15 a=19", "(%a+)=(%d+)") do matches=matches+value end
assert(matches==34)
print(tail(2000,0),matches,names.index9989,string.rep("abc",3,"|"))
"""

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    ref = work / "clang"
    ref.mkdir()
    run("clang", "-O2", "-std=gnu99", "-target", "arm64-apple-macos11", "-c", *sources, cwd=ref)
    clang_lua = link(ref, "lua", "interp")
    clang_luac = link(ref, "luac", "compiler")
    compile_checked(work, sources)
    def executable(name, omit):
        inputs = [f for f in sources if f.stem != omit]
        report = run(cc, target, *pp, "--check", *inputs, "-o", name, cwd=work).decode()
        info = dict(x.split("=", 1) for x in report.split() if "=" in x)
        assert info["gpu_parsed"] == info["functions"] and int(info["units"]) == len(inputs)
        assert int(info["link_inputs"]) == 0 and float(info["link_ms"]) > 0
        print(name, info["gpu_parsed"], "GPU functions, link", info["link_ms"], "ms", flush=True)
        return work / name

    lua = executable("interp", "luac")
    luac = executable("compiler", "lua")

    (work / "test.lua").write_text(fixture)
    expected = run(clang_lua, "-E", "test.lua", cwd=work, timeout=15)
    assert b"Lua 5.4" in expected and b"2001000" in expected
    assert run(lua, "-E", "test.lua", cwd=work, timeout=15) == expected
    for options in ([], ["-s"]):
        for compiler, output in ((clang_luac, "reference.bin"), (luac, "test.bin")):
            run(compiler, *options, "-o", output, "test.lua", cwd=work, timeout=15)
        assert (work / "reference.bin").read_bytes() == (work / "test.bin").read_bytes()
        for interp in (lua, clang_lua):
            for binary in ("reference.bin", "test.bin"):
                assert run(interp, "-E", binary, cwd=work, timeout=15) == expected
    print("Lua source, bytecode and stripped bytecode matched Clang", flush=True)

    # Repeat with the portable switch interpreter for a separate lowering of
    # the same VM. Only lvm.c needs to be rebuilt.
    compile_checked(work, [root / "lvm.c"], "-DLUA_USE_JUMPTABLE=0")
    portable = link(work, "lua", "portable")
    for name in ("test.lua", "test.bin"):
        assert run(portable, "-E", name, cwd=work, timeout=15) == expected
    print("Switch-based Lua VM matched Clang")
