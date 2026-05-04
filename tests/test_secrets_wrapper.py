"""Smoke tests for the Phase D.2 wrapper scripts.

These exercise the bash wrappers under a stubbed `aws` CLI on PATH. The
real Kalshi entrypoint is replaced with a marker script so we can assert
that the wrapper exec'd it with the right env vars.

Run: `pytest tests/test_secrets_wrapper.py -q`
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER_DIR = REPO_ROOT / "scripts" / "deploy" / "wrappers"


def _stub_aws_cli(tmp_path: Path, secrets: dict[str, str]) -> Path:
    """Write a fake `aws` script to tmp_path/bin and return the dir."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    aws = bin_dir / "aws"
    # bash assoc array via case statement; secret name comes after
    # `--secret-id <prefix>/<name>` in argv.
    cases = "\n".join(
        f'    "{name}") echo -n {repr(value)} ;;'
        for name, value in secrets.items()
    )
    aws.write_text(textwrap.dedent(f"""\
        #!/bin/bash
        # stubbed aws-cli for tests
        # parse out --secret-id; assume format "<prefix>/<name>"
        secret_id=""
        for ((i=1; i<=$#; i++)); do
          arg="${{!i}}"
          if [[ "$arg" == "--secret-id" ]]; then
            j=$((i+1)); secret_id="${{!j}}"
          fi
        done
        name="${{secret_id##*/}}"
        case "$name" in
        {cases}
            *) echo "no such secret: $name" >&2; exit 17 ;;
        esac
    """))
    aws.chmod(0o755)
    return bin_dir


def _stub_kalshi_entrypoint(tmp_path: Path, exit_code: int = 0) -> Path:
    """Write a fake /opt/kalshibot4/.venv/bin/kalshibot4-trading marker.

    Returns the directory the wrapper expects (we'll make a symlink into
    /opt at runtime via a chroot... no, we just monkey-patch the wrapper
    path at test time).
    """
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    entry = venv_bin / "kalshibot4-trading"
    entry.write_text(textwrap.dedent(f"""\
        #!/bin/bash
        # marker entrypoint — dumps env to /tmp/kb4-test-env then exits {exit_code}
        env > "$KB4_TEST_DUMP"
        exit {exit_code}
    """))
    entry.chmod(0o755)
    return entry


@pytest.fixture
def patched_wrapper(tmp_path: Path):
    """Materialise a wrapper script under tmp_path with /opt path replaced."""
    src = (WRAPPER_DIR / "kb4-trading-wrapper.sh").read_text()
    venv_bin = tmp_path / "venv" / "bin"
    patched = src.replace(
        "/opt/kalshibot4/.venv/bin/kalshibot4-trading",
        str(venv_bin / "kalshibot4-trading"),
    ).replace(
        # Avoid the shred-or-rm of /etc/kb4/... in tests (we have no /etc/kb4)
        "if [[ -f /etc/kb4/kalshi_private_key.pem ]]; then",
        "if false; then",
    )
    out = tmp_path / "kb4-trading-wrapper.sh"
    out.write_text(patched)
    out.chmod(0o755)
    return out


def test_wrapper_succeeds_with_valid_secrets(tmp_path, patched_wrapper):
    pem = "-----BEGIN PRIVATE KEY-----\nMIIBfake\n-----END PRIVATE KEY-----"
    bin_dir = _stub_aws_cli(tmp_path, {
        "redis_url": "redis://default:p@host:6379/0",
        "kalshi_api_key": "fake_api_key",
        "kalshi_private_key": pem,
        "slack_webhook": "https://hooks.slack.com/services/AAA/BBB/CCC",
    })
    _stub_kalshi_entrypoint(tmp_path)

    env_dump = tmp_path / "envdump.txt"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "AWS_REGION": "us-east-1",
        "KB4_SECRET_PREFIX": "kalshibot4-staging",
        "KB4_TEST_DUMP": str(env_dump),
    }
    result = subprocess.run(
        ["bash", str(patched_wrapper)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, f"wrapper failed: {result.stderr}"
    dump = env_dump.read_text()
    assert "REDIS_URL=redis://default:p@host:6379/0" in dump
    assert "KALSHI_API_KEY=fake_api_key" in dump
    assert "KALSHI_API_SECRET_RSA=-----BEGIN PRIVATE KEY-----" in dump
    assert "KALSHI_PRIVATE_KEY_PATH=" not in dump  # explicitly unset


def test_wrapper_fails_loudly_on_missing_secret(tmp_path, patched_wrapper):
    bin_dir = _stub_aws_cli(tmp_path, {
        # kalshi_private_key intentionally absent
        "redis_url": "redis://default:p@host:6379/0",
        "kalshi_api_key": "fake",
        "slack_webhook": "https://hooks.slack.com/services/x/y/z",
    })
    _stub_kalshi_entrypoint(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "AWS_REGION": "us-east-1",
        "KB4_TEST_DUMP": str(tmp_path / "envdump.txt"),
    }
    result = subprocess.run(
        ["bash", str(patched_wrapper)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "kalshi_private_key" in result.stderr or "no such secret" in result.stderr


def test_wrapper_rejects_placeholder_value(tmp_path, patched_wrapper):
    bin_dir = _stub_aws_cli(tmp_path, {
        "redis_url": "redis://default:p@host:6379/0",
        "kalshi_api_key": "fake",
        "kalshi_private_key": "PLACEHOLDER_SET_VIA_CONSOLE",
        "slack_webhook": "https://hooks.slack.com/services/x/y/z",
    })
    _stub_kalshi_entrypoint(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "AWS_REGION": "us-east-1",
        "KB4_TEST_DUMP": str(tmp_path / "envdump.txt"),
    }
    result = subprocess.run(
        ["bash", str(patched_wrapper)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 12, result.stderr
    assert "placeholder" in result.stderr.lower()


def test_wrapper_rejects_malformed_pem(tmp_path, patched_wrapper):
    bin_dir = _stub_aws_cli(tmp_path, {
        "redis_url": "redis://default:p@host:6379/0",
        "kalshi_api_key": "fake",
        "kalshi_private_key": "not-a-pem-at-all",
        "slack_webhook": "https://hooks.slack.com/services/x/y/z",
    })
    _stub_kalshi_entrypoint(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "AWS_REGION": "us-east-1",
        "KB4_TEST_DUMP": str(tmp_path / "envdump.txt"),
    }
    result = subprocess.run(
        ["bash", str(patched_wrapper)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 13, result.stderr
    assert "BEGIN" in result.stderr
