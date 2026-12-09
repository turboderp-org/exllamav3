"""
Page-cache eviction policy for Linux disk-streamed n-gram / embedding tables (ngram.cu):

EXL3_NGRAM_DONTNEED defaults to "auto", which only enables POSIX_FADV_DONTNEED eviction on
prefill-sized gathers (U >= 512) when either:
  - /proc/meminfo MemAvailable < EXL3_NGRAM_DONTNEED_MIN_FREE_MB (default 4096 MiB), or
  - an explicit numeric -mcr <N> RAM budget is active.
Explicit "0", "1", and "2" / "prefill" overrides remain supported.
"""

import os
import subprocess
import sys

import pytest

from exllamav3.ext import exllamav3_ext as ext

pytestmark = [pytest.mark.nogpu, pytest.mark.platform("linux")]


def _read_mem_available_mb() -> int:
    with open("/proc/meminfo", "r", encoding = "utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def _probe_subprocess(env_updates: dict[str, str | None], code: str) -> str:
    env = os.environ.copy()
    for k, v in env_updates.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    proc = subprocess.run(
        [sys.executable, "-c", f"import torch; from exllamav3.ext import exllamav3_ext as ext; {code}"],
        env = env,
        capture_output = True,
        text = True,
        check = True,
    )
    return proc.stdout.strip()


def test_eval_dontneed_auto_matrix():
    # Default / "auto": off for decode (U < 512) and off on ample RAM without explicit -mcr
    for mode in ("", "auto"):
        assert ext.ngram_eval_dontneed(1, mode, 512, 4096, False) is False
        assert ext.ngram_eval_dontneed(511, mode, 512, 4096, True) is False
        assert ext.ngram_eval_dontneed(512, mode, 4096, 4096, False) is False
        assert ext.ngram_eval_dontneed(4096, mode, 20000, 4096, False) is False

        # Strictly below threshold or explicit numeric -mcr enables eviction for U >= 512
        assert ext.ngram_eval_dontneed(512, mode, 4095, 4096, False) is True
        assert ext.ngram_eval_dontneed(4096, mode, 20000, 4096, True) is True

    # Explicit overrides
    assert ext.ngram_eval_dontneed(4096, "0", 128, 4096, True) is False
    assert ext.ngram_eval_dontneed(1, "1", 65536, 4096, False) is True
    for mode in ("2", "prefill"):
        assert ext.ngram_eval_dontneed(511, mode, 65536, 4096, False) is False
        assert ext.ngram_eval_dontneed(512, mode, 65536, 4096, False) is True


def test_live_auto_respects_mem_available_and_explicit_mcr():
    avail_mb = _read_mem_available_mb()
    low_thresh = str(max(1, avail_mb - 512)) if avail_mb > 1024 else "1"
    high_thresh = str(avail_mb + 4096)

    # Default (unset -> auto) on ample MemAvailable: stays off even at prefill U=1024,
    # and toggles on when explicit numeric -mcr budget is enabled.
    if avail_mb > 1024:
        out = _probe_subprocess(
            {
                "EXL3_NGRAM_DONTNEED": None,
                "EXL3_NGRAM_DONTNEED_MIN_FREE_MB": low_thresh,
                "EXL3_MOE_RAM_BUDGET_MB": None,
            },
            "a = ext.ngram_gather_dontneed_for_rows(64);"
            "b = ext.ngram_gather_dontneed_for_rows(1024);"
            "ext.ngram_set_explicit_ram_budget(True);"
            "c = ext.ngram_gather_dontneed_for_rows(64);"
            "d = ext.ngram_gather_dontneed_for_rows(1024);"
            "ext.ngram_set_explicit_ram_budget(False);"
            "e = ext.ngram_gather_dontneed_for_rows(1024);"
            "print(a, b, c, d, e)",
        )
        assert out == "False False False True False"

        # EXL3_MOE_RAM_BUDGET_MB=auto stays off on ample RAM; numeric budget turns it on.
        out_auto = _probe_subprocess(
            {
                "EXL3_NGRAM_DONTNEED": "auto",
                "EXL3_NGRAM_DONTNEED_MIN_FREE_MB": low_thresh,
                "EXL3_MOE_RAM_BUDGET_MB": "auto",
            },
            "print(ext.ngram_gather_dontneed_for_rows(1024))",
        )
        assert out_auto == "False"

        out_num = _probe_subprocess(
            {
                "EXL3_NGRAM_DONTNEED": "auto",
                "EXL3_NGRAM_DONTNEED_MIN_FREE_MB": low_thresh,
                "EXL3_MOE_RAM_BUDGET_MB": "3584",
            },
            "print(ext.ngram_gather_dontneed_for_rows(64), ext.ngram_gather_dontneed_for_rows(1024))",
        )
        assert out_num == "False True"

    # When MemAvailable < min_free_mb, auto enables eviction for U >= 512 without -mcr
    out_low = _probe_subprocess(
        {
            "EXL3_NGRAM_DONTNEED": "auto",
            "EXL3_NGRAM_DONTNEED_MIN_FREE_MB": high_thresh,
            "EXL3_MOE_RAM_BUDGET_MB": None,
        },
        "print(ext.ngram_gather_dontneed_for_rows(64), ext.ngram_gather_dontneed_for_rows(1024))",
    )
    assert out_low == "False True"

    # Explicit EXL3_NGRAM_DONTNEED=0 disables even below threshold
    out_off = _probe_subprocess(
        {
            "EXL3_NGRAM_DONTNEED": "0",
            "EXL3_NGRAM_DONTNEED_MIN_FREE_MB": high_thresh,
            "EXL3_MOE_RAM_BUDGET_MB": "3584",
        },
        "print(ext.ngram_gather_dontneed_for_rows(64), ext.ngram_gather_dontneed_for_rows(1024))",
    )
    assert out_off == "False False"
