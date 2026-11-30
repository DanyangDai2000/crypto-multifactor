"""数据冻结清单：让第三方能确认「你手上的数据和我跑出 2.9001 的那份是同一份」。

为什么不能只靠 `symbol_metadata.csv`
-----------------------------------
清单只说明「有哪些合约、何时上架下架」，不说明「文件内容有没有被改过」。
换一台机器重下 klines，行数可能一样而浮点末位不同；这类差异不会让净值变
2.90，但会让「复现失败」的归因失效——到底是代码问题还是数据问题，说不清。

做法
----
对 `data/` 下每个输入文件算 sha256，再对所有 (相对路径, sha256) 排序后
做一次 merkle 根，得到**整个数据集的单一指纹**。分目录再各算一个子树指纹，
方便定位是哪一块变了。

两个文件写进 `data/metadata/`（该目录进 git，`data/raw|interim|processed` 不进）：
    freeze_manifest.csv   path,bytes,sha256    每个文件一行
    freeze_digest.txt     root/files/bytes + 四个子树指纹

运行：
    .venv/bin/python scripts/verify.py freeze            # 校验（默认）
    .venv/bin/python scripts/verify.py freeze --write    # 生成 / 覆盖清单
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

from crypto_mf.paths import DATA

DIRS = ("raw", "interim", "processed", "metadata")
SELF = {"freeze_manifest.csv", "freeze_digest.txt"}
MANIFEST = DATA / "metadata" / "freeze_manifest.csv"
DIGEST = DATA / "metadata" / "freeze_digest.txt"
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def discover() -> List[Path]:
    out: List[Path] = []
    for d in DIRS:
        base = DATA / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name not in SELF:
                out.append(p)
    return out


def scan() -> Dict[str, Tuple[int, str]]:
    res: Dict[str, Tuple[int, str]] = {}
    for p in discover():
        res[str(p.relative_to(DATA))] = (p.stat().st_size, sha256_file(p))
    return res


def merkle(items: List[Tuple[str, str]]) -> str:
    """对 (相对路径, sha256) 排序拼接后取 sha256，前 16 位。"""
    payload = "\n".join(f"{k}\t{v}" for k, v in sorted(items))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def summarize(calc: Dict[str, Tuple[int, str]]) -> Tuple[str, Dict[str, str], int]:
    per_dir: Dict[str, str] = {}
    for d in DIRS:
        sub = [(k, v[1]) for k, v in calc.items() if k.split("/")[0] == d]
        if sub:
            per_dir[d] = merkle(sub)
    root = merkle([(k, v[1]) for k, v in calc.items()])
    total = sum(v[0] for v in calc.values())
    return root, per_dir, total


def write(calc: Dict[str, Tuple[int, str]]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    lines = ["path,bytes,sha256"]
    for k in sorted(calc):
        size, sha = calc[k]
        lines.append(f"{k},{size},{sha}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")

    root, per_dir, total = summarize(calc)
    out = [
        f"root={root}",
        f"files={len(calc)}",
        f"bytes={total}",
    ]
    out += [f"{d}={per_dir[d]}" for d in DIRS if d in per_dir]
    DIGEST.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"  已写入 {MANIFEST.relative_to(DATA.parent)}（{len(calc)} 个文件）")
    print(f"  已写入 {DIGEST.relative_to(DATA.parent)}")
    print(f"  数据集指纹 {root}")


def load_manifest() -> Dict[str, Tuple[int, str]]:
    out: Dict[str, Tuple[int, str]] = {}
    if not MANIFEST.exists():
        return out
    for i, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines()):
        if i == 0 or not line.strip():
            continue
        path, size, sha = line.rsplit(",", 2)
        out[path] = (int(size), sha)
    return out


def main(write_mode: bool = False) -> int:
    calc = scan()
    if write_mode or not MANIFEST.exists():
        write(calc)
        return 0

    saved = load_manifest()
    missing = sorted(set(saved) - set(calc))
    extra = sorted(set(calc) - set(saved))
    changed = sorted(k for k in set(saved) & set(calc) if saved[k][1] != calc[k][1])

    root, per_dir, total = summarize(calc)
    saved_root = digest_root()
    print(f"  文件 {len(calc)} 个 / {total / 1e6:.1f} MB")
    print(f"  当前指纹 {root}")
    print(f"  清单指纹 {saved_root}")
    for name, items in (("缺失", missing), ("多出", extra), ("内容变化", changed)):
        if items:
            print(f"  [{name}] {len(items)} 个：{items[:5]}{' …' if len(items) > 5 else ''}")

    ok = not (missing or extra or changed) and root == saved_root
    if not ok:
        print("  [FAIL] 数据与冻结清单不一致；确认数据版本后可用 --write 重签")
    return 0 if ok else 1


def digest_root() -> str:
    if not DIGEST.exists():
        return ""
    for line in DIGEST.read_text(encoding="utf-8").splitlines():
        if line.startswith("root="):
            return line.split("=", 1)[1].strip()
    return ""


if __name__ == "__main__":
    import sys

    raise SystemExit(main(write_mode="--write" in sys.argv))
