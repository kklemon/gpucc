"""Compare the SQLite 3.47.2 shell on Apple Silicon with an independent Clang build."""
from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile

if len(sys.argv) != 3 or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_sqlite.py GPUCC SQLITE_AMALGAMATION_DIR")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
target = "--target=arm64-darwin"
fixture = r"""
.bail on
.headers on
.mode list
select sqlite_version(), sum(value), count(*) from generate_series(1,1000);
create table items(id integer primary key, name text, cost integer);
begin;
insert into items select value, printf('part-%05d',value), value*31%101
from generate_series(1,10000);
commit;
create index by_cost on items(cost);
select count(*), sum(cost), min(name), max(name) from items;
select id,name,cost from items where cost=84 order by id limit 7;
select id, row_number() over(order by cost,id) as rank from items order by rank limit 12;
select 'item-421' regexp '^item-[0-9]+$', '42' regexp 'abc';
.mode box
select name,cost from items order by cost desc,id limit 6;
.mode json
select 'a"' as a, 0.25 as b, null as c, char(10) as d, 'π' as e;
.mode quote
select 'alpha', 'β', x'00FF', 1.25, null;
.mode csv
select 'one,two', 'quote"here', 'xyz'||char(10)||'123';
.mode list
.parameter init
.parameter set @key 123
select * from items where id=@key;
.schema
.databases
.help
pragma integrity_check;
"""


def run(*argv, data=None):
    return subprocess.check_output(argv, cwd=work, env=env, input=data, timeout=120)


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    env = dict(os.environ, HOME=tmp, LC_ALL="C")
    source = root / "shell.c"
    run(cc, target, "--cpu", source)
    expected = (work / "shell.o").read_bytes()
    report = run(cc, target, "--check", source).decode()
    print(report, end="", flush=True)
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    assert int(stats["functions"]) > 0 and stats["functions"] == stats["gpu_parsed"]
    assert (work / "shell.o").read_bytes() == expected
    # Both shells use the same engine. The system library on macOS lacks
    # the extension entry points used by the unmodified shell.
    run("clang", "-O1", "-c", root / "sqlite3.c", "-o", "engine.o")
    run("clang", "-O1", source, "engine.o", "-o", "reference")
    run("clang", "shell.o", "engine.o", "-o", "native")

    def query(name, sql, db=":memory:"):
        return run(work / name, "-batch", "-bail", "-init", os.devnull, db, data=sql.encode())

    ref = query("reference", fixture)
    assert b"500500" in ref and b"10000" in ref and b"ok" in ref
    assert query("native", fixture) == ref
    (work / "input.csv").write_text('name,code\n"A,B",11\nquote,12\nsnow,13\n')
    import_sql = ".mode csv\n.import input.csv data\nselect * from data order by code;\n"
    dump_sql = "pragma integrity_check;\n.dump\n"
    assert query("native", import_sql, "native.db") == query("reference", import_sql, "ref.db")
    assert query("reference", dump_sql, "native.db") == query("native", dump_sql, "ref.db")
    assert (work / "native.db").read_bytes() == (work / "ref.db").read_bytes()
    print("SQLite shell output, CSV import, database files and cross-read dumps matched Clang")
