"""Count actual Kbuild inputs, reference bytes and verified linked instructions."""
from collections import Counter, defaultdict
import argparse
import bisect
import json
from pathlib import Path
import re
import statistics

from elftools.elf.elffile import ELFFile


def functions(elf):
    for s in elf.get_section_by_name(".symtab").iter_symbols():
        if s["st_info"]["type"] == "STT_FUNC" and s["st_size"]:
            yield s.name, s["st_size"], s["st_value"], s["st_shndx"]


def matches(body, linked, relocations):
    # Relocations can change the whole ADRP/ADD pair (linker relaxation).
    # Never include a relocated word in the byte-identical count.
    prev = 0
    for i in relocations:
        if body[prev:i] != linked[prev:i]:
            return False
        prev = i + 4
    return body[prev:] == linked[prev:]


def inventory():
    counts, cost, fallback = Counter(), Counter(), Counter()
    frames = []
    selected = {}
    for job in json.loads(Path("jobs.json").read_text()):
        obj = Path(job[0])
        names = set()
        report = (Path("split") / obj).with_suffix(".tsv")
        lines = report.read_text().splitlines()
        for row in lines:
            fn, size, kind, frame = row.split("\t")
            counts["functions"] += 1
            counts["ir_instructions"] += int(size)
            if kind == "gpu":
                names.add(fn)
                frames.append(int(frame))
                counts["selected_functions"] += 1
                counts["selected_ir_instructions"] += int(size)
            else:
                fallback[kind] += 1
                cost[kind] += int(size)
        counts["files"] += 1
        status = "empty" if not lines else "none" if not names else "all" if len(names) == len(lines) else "some"
        counts["files_" + status] += 1
        if names:
            selected[obj] = names
        with (Path("backups") / obj).open("rb") as f:
            for name, size, _, _ in functions(ELFFile(f)):
                counts["reference_function_bytes"] += size
                if name in names:
                    counts["selected_reference_function_bytes"] += size
    counts["max_frame"] = max(frames)
    counts["median_frame"] = statistics.median(frames)
    return selected, dict(counts=counts, fallback_functions=fallback, fallback_ir=cost)


def audit(selected, flavor):
    directory = Path(flavor)
    image = (directory / "Image").read_bytes()
    pcs = sorted({int(pc, 16) for pc in re.findall(
        "^0x([0-9a-f]+):", (directory / "trace.log").read_text(), re.M)})
    linked = defaultdict(list)
    counts = Counter(image_bytes=len(image))
    with (directory / "vmlinux").open("rb") as f:
        elf = ELFFile(f)
        base = elf.get_section_by_name(".head.text")["sh_addr"]
        for name, size, addr, _ in functions(elf):
            linked[name, size].append(addr)
            counts["linked_function_symbols"] += 1
    verified, touched = set(), set()
    for obj, expected in selected.items():
        names = set(expected)
        with (Path("objmac") / obj).open("rb") as f:
            elf = ELFFile(f)
            reloc = defaultdict(set)
            text = {}
            for i, sec in enumerate(elf.iter_sections()):
                if sec["sh_type"] == "SHT_RELA":
                    for rel in sec.iter_relocations():
                        if rel["r_info_type"] not in (275, 277, 283):
                            raise ValueError(f"Unexpected fixup in {obj}")
                        reloc[sec["sh_info"]].add(rel["r_offset"])
                if sec["sh_flags"] & 4:
                    text[i] = sec.data()
            for name, size, start, section in functions(elf):
                names.remove(name)
                key = name, size
                body = text[section][start:start+size]
                fixes = [i for i in range(0, size, 4) if start+i in reloc[section]]
                for addr in linked[key]:
                    if addr in verified:
                        continue
                    pos = addr - base
                    if not matches(body, image[pos:pos+size], fixes):
                        continue
                    verified.add(addr)
                    counts["verified_functions"] += 1
                    counts["verified_code_bytes"] += size
                    counts["unchanged_words"] += size//4 - len(fixes)
                    counts["relocated_words_excluded"] += len(fixes)
                    if bisect.bisect_left(pcs, addr) < bisect.bisect_left(pcs, addr+size):
                        counts["traced_functions"] += 1
                        touched.add(name)
                    break
                else:
                    # Includes unselected archive members, overridden weak
                    # definitions and duplicate local names. Give no credit.
                    counts["unmatched"] += 1
            if names:
                raise ValueError(f"Missing definitions in {obj}: {names}")
    log = (directory / "boot.log").read_text()
    if "ARM64_INIT_OK" not in log or "2 CPUs" not in log or "Power down" not in log:
        raise ValueError("missing boot markers")
    if flavor == "exercise":
        required = {"gcd", "int_pow", "int_sqrt", "lcm", "lcm_not_zero", "bsearch",
                    "__sw_hweight8", "__sw_hweight16", "__sw_hweight32", "__sw_hweight64"}
        if required - touched or "GPUCC_ARM64_PASS 4096 inputs, 40960 checks" not in log:
            raise ValueError(f"exercise failed, missing trace entries {required - touched}")
    if 2*len(verified) <= counts["linked_function_symbols"]:
        raise ValueError("less than a majority of linked function symbols verified")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", choices=["gpu", "exercise"])
    args = parser.parse_args()
    selected, data = inventory()
    for image in args.images:
        data["linked"] = audit(selected, image)
        result = json.dumps(data, sort_keys=True, indent=2)
        (Path(image) / "audit.json").write_text(result+"\n")
        print(result)
