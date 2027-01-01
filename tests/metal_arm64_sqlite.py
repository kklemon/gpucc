"""Compare the SQLite 3.47.2 engine and shell on Apple Silicon with an independent Clang build."""
from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
if len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_sqlite.py GPUCC SQLITE_AMALGAMATION_DIR [--native-pp]")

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


database = r"""
.bail on
pragma journal_mode=wal;
pragma page_size;
pragma foreign_keys=ON;
create table parent(id integer primary key, code text unique);
create table child(id integer primary key, pid references parent(id), weight real,
                   label text generated always as (printf('%05d-%03d',id,pid)) stored);
with recursive nums(n) as (values(1) union all select n+1 from nums where n<127)
insert into parent select n, 'key-'||n from nums;
begin;
with recursive n(i) as (values(1) union all select i+1 from n where i<30000)
insert into child(id,pid,weight) select i,(i*13)%127+1,i*0.0625-99.125 from n;
savepoint keep;
delete from child where id%2=0;
select count(*),sum(id),sum(weight) from child;
rollback to keep;
release keep;
commit;
create index by_parent on child(pid,weight desc);
begin immediate;
delete from child where id%19=0;
update child set weight=weight+1.25 where pid%11=0;
commit;
select count(*),min(label),max(label),sum(weight) from child;
select code, round(sum(weight),3),max(label)
from parent join child on pid=parent.id group by pid order by 2 desc,code limit 20;
with top as (select id,pid,label,dense_rank() over(partition by pid order by weight desc) r
             from child where pid<4)
select id,pid,label from top where r<=5 order by pid,r;
select json_extract('{"v":[3,1,4]}','$.v[2]'),json_group_array(value)
from json_each('[true,false,null,123.5,"foo"]');
select strftime('%Y-%m-%d','2024-02-28','+1 day'), julianday('1999-12-31 12:00:00');
select printf('%!.17g',1.0/10), printf('%!.17g',1e-199),cast(9.223372036854775808e18 as integer);
select hex(zeroblob(8)), replace('abcd','bc','π'), unicode('π'), length('βeta');
pragma foreign_key_check;
pragma integrity_check;
pragma wal_checkpoint(truncate);
vacuum;
pragma integrity_check;
"""

def run(*argv, data=None):
    return subprocess.check_output(argv, cwd=work, env=env, input=data, timeout=120)


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    env = dict(os.environ, HOME=tmp, LC_ALL="C")
    sources = [root / "sqlite3.c", root / "shell.c"]
    objects = [work / "sqlite3.o", work / "shell.o"]
    run(cc, target, *pp, "--cpu", *sources)
    expected = [obj.read_bytes() for obj in objects]
    report = run(cc, target, *pp, "--check", *sources).decode()
    print(report, end="", flush=True)
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    if pp:
        assert stats["pp"] == "native" and int(stats["pp_candidates"]) > 0
    assert int(stats["functions"]) > 0 and stats["functions"] == stats["gpu_parsed"]
    assert int(stats["units"]) == 2 and [obj.read_bytes() for obj in objects] == expected
    record_coverage(stats)
    mixed = run(cc, target, *pp, "--check", "--arm-gpu-limit", "256", *sources).decode()
    share = dict(x.split("=", 1) for x in mixed.split() if "=" in x)
    assert 0 < int(share["gpu_parse_tokens"]) < int(share["definition_tokens"])
    assert [obj.read_bytes() for obj in objects] == expected
    adaptive = run(cc, target, *pp, "--arm-auto", "--check", *sources).decode()
    share = dict(x.split("=",1) for x in adaptive.split() if "=" in x)
    assert share["arm_auto"] == "1" and share["arm_cpu_units"] == "0"
    assert share["gpu_macho_objects"] == "0"
    assert 0 < int(share["gpu_parsed"]) < int(share["functions"])
    assert share["gpu_declarations"] == share["arm_declarations"]
    assert [obj.read_bytes() for obj in objects] == expected
    # Cross-link the translation units to check both sides of their ABI.
    for src in sources:
        run("clang", "-O1", "-c", src, "-o", "ref_"+src.stem+".o")
    run("clang", "ref_shell.o", "ref_sqlite3.o", "-o", "reference")
    run("clang", "ref_shell.o", "sqlite3.o", "-o", "engine")
    run("clang", "shell.o", "ref_sqlite3.o", "-o", "shell")
    run("clang", "shell.o", "sqlite3.o", "-o", "native")

    def query(name, sql, db=":memory:"):
        return run(work / name, "-batch", "-bail", "-init", os.devnull, db, data=sql.encode())

    ref = query("reference", fixture)
    assert b"500500" in ref and b"10000" in ref and b"ok" in ref
    for name in ("engine", "shell", "native"):
        assert query(name, fixture) == ref, name
    baseline = query("reference", database, "reference.db")
    assert baseline.endswith(b"ok\n0|0|0\nok\n"), baseline[-200:]
    assert query("native", database, "gpucc.db") == baseline
    assert (work / "reference.db").read_bytes() == (work / "gpucc.db").read_bytes()
    check = "pragma integrity_check; select sum(id),sum(weight) from child;\n"
    assert query("native", check, "reference.db") == query("reference", check, "gpucc.db")
    (work / "input.csv").write_text('name,code\n"A,B",11\nquote,12\nsnow,13\n')
    import_sql = ".mode csv\n.import input.csv data\nselect * from data order by code;\n"
    dump_sql = "pragma integrity_check;\n.dump\n"
    assert query("native", import_sql, "native.db") == query("reference", import_sql, "ref.db")
    assert query("reference", dump_sql, "native.db") == query("native", dump_sql, "ref.db")
    assert (work / "native.db").read_bytes() == (work / "ref.db").read_bytes()
    print("SQLite engine and shell matched Clang, including WAL, CSV and database files")
