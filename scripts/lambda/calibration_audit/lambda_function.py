"""
KB4 Nightly Calibration Audit Lambda

FIX-EMOS-4: in addition to the original calibration audit, this handler also
emits per-station-target freshness metrics for the EMOS training-sample
corpus on S3 (``s3://${S3_BUCKET}/training_samples/{station}/{target}/``):

  * ``KB4/Calibration:TrainingSampleAge`` — days since the most-recent
    training-sample object LastModified for that pair.
  * ``KB4/Calibration:StationTrainingN`` — count of objects whose filename
    date (``YYYY-MM-DD.json``) falls inside the rolling 30-day window
    ending today (UTC).

These feed the ``kb4-emos-calibration`` dashboard and the
``kb4-training-sample-stale`` / ``kb4-training-n-below-floor`` alarms.

FIX-EMOS-7 (parallel work) will append per-station EMOS coefficient
observability metrics (``StationCoefBoundPegged``, ``StationCoefAge``).
The ``_emit_freshness_metrics`` block below is deliberately self-contained
so FIX-EMOS-7 can drop in a sibling helper without touching this code.

Pulls all settlements from Kalshi /trade-api/v2/portfolio/settlements (paginated),
filters to last 30 days, computes per-leg calibration metrics:
- Brier score (overall, 30d, 7d)
- ECE (10 bins of width 0.1)
- Log loss
- BSS vs climatology
- Per-band hit/predicted gap and ROI
- Per-side (yes/no) breakdown
- 7d vs 30d drift per band

Emits CloudWatch metrics under namespace KB4/Calibration, writes a markdown
audit to S3, and (if max 7d band gap exceeds 5%) publishes an alert to SNS.

Secrets:
  kalshibot4-staging/kalshi_api_key       -> bare UUID string
  kalshibot4-staging/kalshi_private_key   -> PEM string

NEVER prints/logs the PEM or API key.
"""
import os
import re  # FIX-EMOS-4
import time
import json
import math
import base64
import datetime as dt
import logging
from collections import defaultdict

import boto3
import requests
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding

LOG = logging.getLogger()
LOG.setLevel(logging.INFO)

# --- Config ---
REGION = os.environ.get("AWS_REGION", "us-east-1")
KALSHI_HOST = os.environ.get("KALSHI_HOST", "https://api.elections.kalshi.com")
SECRET_API_KEY = os.environ.get("SECRET_API_KEY", "kalshibot4-staging/kalshi_api_key")
SECRET_PEM = os.environ.get("SECRET_PEM", "kalshibot4-staging/kalshi_private_key")
S3_BUCKET = os.environ.get("S3_BUCKET", "kalshibot4-staging")
S3_PREFIX = os.environ.get("S3_PREFIX", "calibration_audits")
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "arn:aws:sns:us-east-1:569016464204:kb4-alerts")
METRIC_NAMESPACE = os.environ.get("METRIC_NAMESPACE", "KB4/Calibration")
ALERT_BAND_GAP_7D = float(os.environ.get("ALERT_BAND_GAP_7D", "0.05"))
ALERT_MIN_N_7D = int(os.environ.get("ALERT_MIN_N_7D", "30"))

# FIX-EMOS-4: training-sample freshness configuration. Stations + targets
# match the production roster used by ingestion + EMOS refit. Keep this
# list in sync with ``src/kalshibot4/shared/stations.py``; out-of-sync
# entries surface as missing metrics, never as wrong metrics.
TRAINING_SAMPLES_PREFIX = os.environ.get(
    "TRAINING_SAMPLES_PREFIX", "training_samples"
)
TRAINING_STATIONS = [
    s.strip()
    for s in os.environ.get(
        "TRAINING_STATIONS",
        "KATL,KBOS,KDCA,KDEN,KDFW,KHOU,KLAS,KLAX,KMDW,KMIA,KMSP,KNYC,KPHX,KSEA,KSFO",
    ).split(",")
    if s.strip()
]
TRAINING_TARGETS = [
    t.strip()
    for t in os.environ.get("TRAINING_TARGETS", "max,min").split(",")
    if t.strip()
]
TRAINING_N_WINDOW_DAYS = int(os.environ.get("TRAINING_N_WINDOW_DAYS", "30"))

_secrets = boto3.client("secretsmanager", region_name=REGION)
_cw = boto3.client("cloudwatch", region_name=REGION)
_s3 = boto3.client("s3", region_name=REGION)
_sns = boto3.client("sns", region_name=REGION)


def _get_secret(name):
    """Fetch a secret value. Never log the result."""
    resp = _secrets.get_secret_value(SecretId=name)
    return resp.get("SecretString") or base64.b64decode(resp["SecretBinary"]).decode()


def _signer(pem_bytes, key_id):
    priv = serialization.load_pem_private_key(pem_bytes, password=None)

    def signed_get(path, params=None):
        ts = str(int(time.time() * 1000))
        msg = (ts + "GET" + path).encode()
        sig = priv.sign(
            msg,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
        h = {
            "KALSHI-ACCESS-KEY": key_id,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts,
        }
        r = requests.get(KALSHI_HOST + path, headers=h, params=params or {}, timeout=20)
        r.raise_for_status()
        return r.json()

    return signed_get


def _fetch_all_settlements(signed_get):
    out = []
    cursor = None
    for _ in range(60):  # safety upper bound
        params = {"limit": 1000}
        if cursor:
            params["cursor"] = cursor
        d = signed_get("/trade-api/v2/portfolio/settlements", params)
        s = d.get("settlements", []) or []
        out.extend(s)
        cursor = d.get("cursor")
        if not cursor or not s:
            break
    return out


def _build_records(settlements):
    """Each settlement contributes up to 2 records (yes leg, no leg)."""
    recs = []
    for s in settlements:
        ticker = s.get("ticker", "")
        result = s.get("market_result", "")
        yes_n = float(s.get("yes_count_fp", 0) or 0)
        no_n = float(s.get("no_count_fp", 0) or 0)
        yes_cost = float(s.get("yes_total_cost_dollars", 0) or 0) * 100  # cents
        no_cost = float(s.get("no_total_cost_dollars", 0) or 0) * 100
        settled = s.get("settled_time", "")

        if yes_n > 0 and yes_cost > 0:
            avg = yes_cost / yes_n
            if 1 <= avg <= 99:
                recs.append({
                    "implied": avg / 100.0,
                    "won": result == "yes",
                    "cost_cents": yes_cost,
                    "payoff_cents": yes_n * 100 if result == "yes" else 0,
                    "ticker": ticker,
                    "side": "yes",
                    "settled": settled,
                })
        if no_n > 0 and no_cost > 0:
            avg = no_cost / no_n
            if 1 <= avg <= 99:
                recs.append({
                    "implied": avg / 100.0,
                    "won": result == "no",
                    "cost_cents": no_cost,
                    "payoff_cents": no_n * 100 if result == "no" else 0,
                    "ticker": ticker,
                    "side": "no",
                    "settled": settled,
                })
    return recs


def _parse_time(s):
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _filter_recent(records, days, now):
    cutoff = now - dt.timedelta(days=days)
    out = []
    for r in records:
        t = _parse_time(r["settled"])
        if t is not None and t >= cutoff:
            out.append(r)
    return out


def _brier(recs):
    if not recs:
        return None
    return sum((r["implied"] - (1 if r["won"] else 0)) ** 2 for r in recs) / len(recs)


def _log_loss(recs):
    if not recs:
        return None
    s = 0.0
    for r in recs:
        p = max(min(r["implied"], 0.999), 0.001)
        s += -(math.log(p) if r["won"] else math.log(1 - p))
    return s / len(recs)


def _bands(recs):
    """Return dict band_idx -> {n,won,implied_sum,cost,payoff}."""
    b = defaultdict(lambda: {"n": 0, "won": 0, "implied_sum": 0.0, "cost": 0.0, "payoff": 0.0})
    for r in recs:
        idx = min(int(r["implied"] * 10), 9)
        d = b[idx]
        d["n"] += 1
        d["won"] += 1 if r["won"] else 0
        d["implied_sum"] += r["implied"]
        d["cost"] += r["cost_cents"]
        d["payoff"] += r["payoff_cents"]
    return b


def _ece(bands, total_n):
    if not total_n:
        return None
    return sum(
        abs(d["won"] / d["n"] - d["implied_sum"] / d["n"]) * (d["n"] / total_n)
        for d in bands.values() if d["n"] > 0
    )


def _max_band_gap(bands, min_n=1):
    worst = 0.0
    for d in bands.values():
        if d["n"] < min_n:
            continue
        gap = abs(d["won"] / d["n"] - d["implied_sum"] / d["n"])
        if gap > worst:
            worst = gap
    return worst


def _bss_vs_climatology(recs, brier):
    if not recs or brier is None:
        return None
    p_bar = sum(1 for r in recs if r["won"]) / len(recs)
    ref = p_bar * (1 - p_bar)
    if ref == 0:
        return None
    return 1 - brier / ref


def _band_label(idx):
    return f"[{idx*10:>2d}-{(idx+1)*10:>2d}c]"


def _format_report(now, n_total, n_30d, n_7d, recs_30d, recs_7d, by_side_30d):
    bands_30 = _bands(recs_30d)
    bands_7 = _bands(recs_7d)

    brier_30 = _brier(recs_30d)
    brier_7 = _brier(recs_7d)
    brier_all = None  # placeholder, set by caller if desired
    ece_30 = _ece(bands_30, len(recs_30d))
    log_loss_30 = _log_loss(recs_30d)
    bss_30 = _bss_vs_climatology(recs_30d, brier_30)
    max_gap_30 = _max_band_gap(bands_30)
    max_gap_7 = _max_band_gap(bands_7)

    # Drift per band (gap_7d - gap_30d)
    drift_max = 0.0
    drift_rows = []
    for idx in range(10):
        d30 = bands_30.get(idx)
        d7 = bands_7.get(idx)
        if not d30 or d30["n"] == 0:
            continue
        gap30 = d30["won"] / d30["n"] - d30["implied_sum"] / d30["n"]
        if d7 and d7["n"] >= 3:
            gap7 = d7["won"] / d7["n"] - d7["implied_sum"] / d7["n"]
            drift = gap7 - gap30
            if abs(drift) > abs(drift_max):
                drift_max = drift
            drift_rows.append((idx, d30["n"], gap30, d7["n"], gap7, drift))
        else:
            drift_rows.append((idx, d30["n"], gap30, d7["n"] if d7 else 0, None, None))

    lines = []
    lines.append(f"# KB4 Calibration Audit — {now.strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("")
    lines.append(f"Settlements pulled (all-time): **{n_total}**")
    lines.append(f"Calibration legs — 30d: **{n_30d}**, 7d: **{n_7d}**")
    lines.append("")
    lines.append("## Headline metrics (last 30 days)")
    lines.append("")
    lines.append(f"- **Brier score (30d):** {brier_30:.4f}" if brier_30 is not None else "- Brier (30d): n/a")
    lines.append(f"- **Brier score (7d):** {brier_7:.4f}" if brier_7 is not None else "- Brier (7d): n/a")
    lines.append(f"- **ECE (30d):** {ece_30:.4f}" if ece_30 is not None else "- ECE (30d): n/a")
    lines.append(f"- **Log loss (30d):** {log_loss_30:.4f}" if log_loss_30 is not None else "- Log loss (30d): n/a")
    lines.append(f"- **BSS vs climatology (30d):** {bss_30:+.4f}" if bss_30 is not None else "- BSS (30d): n/a")
    lines.append(f"- **Max band gap |hit-predicted| (30d):** {max_gap_30:.4f}")
    lines.append(f"- **Max band gap |hit-predicted| (7d):** {max_gap_7:.4f}")
    lines.append(f"- **Max 7d-vs-30d drift (signed):** {drift_max:+.4f}")
    lines.append("")
    lines.append("## Per-band table (last 30d)")
    lines.append("")
    lines.append("| price_band | n | avg_paid | emp_hit | gap | pnl_$ | roi |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    overall_n = overall_won = 0
    overall_cost = overall_pay = 0.0
    for idx in range(10):
        d = bands_30.get(idx)
        if not d or d["n"] == 0:
            continue
        avg = d["implied_sum"] / d["n"]
        hit = d["won"] / d["n"]
        pnl = d["payoff"] - d["cost"]
        roi = pnl / max(d["cost"], 1)
        lines.append(
            f"| {_band_label(idx)} | {d['n']} | {avg:.3f} | {hit:.3f} | {hit-avg:+.3f} | "
            f"${pnl/100:+.2f} | {roi:+.2%} |"
        )
        overall_n += d["n"]
        overall_won += d["won"]
        overall_cost += d["cost"]
        overall_pay += d["payoff"]
    if overall_n:
        overall_pnl = overall_pay - overall_cost
        lines.append(
            f"| **TOTAL** | **{overall_n}** |  | **{overall_won/overall_n:.3f}** |  | "
            f"**${overall_pnl/100:+.2f}** | **{overall_pnl/max(overall_cost,1):+.2%}** |"
        )
    lines.append("")
    lines.append("## 7d vs 30d drift")
    lines.append("")
    lines.append("| price_band | n_30d | gap_30d | n_7d | gap_7d | drift |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for idx, n30, g30, n7, g7, drift in drift_rows:
        g7s = f"{g7:+.3f}" if g7 is not None else "—"
        ds = f"{drift:+.3f}" if drift is not None else "—"
        lines.append(f"| {_band_label(idx)} | {n30} | {g30:+.3f} | {n7} | {g7s} | {ds} |")
    lines.append("")
    lines.append("## By side (last 30d)")
    lines.append("")
    lines.append("| side | n | hit | avg_pred | gap | brier | ROI |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for side in ("yes", "no"):
        sub = by_side_30d.get(side, [])
        if not sub:
            continue
        n = len(sub)
        won = sum(1 for r in sub if r["won"])
        cost = sum(r["cost_cents"] for r in sub)
        pay = sum(r["payoff_cents"] for r in sub)
        avg_p = sum(r["implied"] for r in sub) / n
        brier = sum((r["implied"] - (1 if r["won"] else 0)) ** 2 for r in sub) / n
        roi = (pay - cost) / max(cost, 1)
        lines.append(
            f"| {side} | {n} | {won/n:.3f} | {avg_p:.3f} | {won/n - avg_p:+.3f} | "
            f"{brier:.4f} | {roi:+.2%} |"
        )
    lines.append("")
    lines.append("## Last 7 days summary")
    lines.append("")
    if recs_7d:
        n = len(recs_7d)
        won = sum(1 for r in recs_7d if r["won"])
        cost = sum(r["cost_cents"] for r in recs_7d)
        pay = sum(r["payoff_cents"] for r in recs_7d)
        avg_p = sum(r["implied"] for r in recs_7d) / n
        brier = _brier(recs_7d)
        lines.append(f"- n={n} hit={won/n:.3f} avg_pred={avg_p:.3f} gap={won/n-avg_p:+.3f}")
        lines.append(f"- Brier={brier:.4f}  P&L=${(pay-cost)/100:+.2f}  ROI={(pay-cost)/max(cost,1):+.2%}")
    else:
        lines.append("- No settlements in last 7 days.")
    lines.append("")
    lines.append(f"_Generated by `kb4-calibration-audit` Lambda at {now.isoformat()}_")

    metrics = {
        "Brier30d": brier_30,
        "Brier7d": brier_7,
        "ECE30d": ece_30,
        "LogLoss30d": log_loss_30,
        "BSS30d": bss_30,
        "MaxBandGapAbs30d": max_gap_30,
        "MaxBandGapAbs7d": max_gap_7,
        "Drift7v30Max": abs(drift_max),
        "SettlementsCount30d": float(len(recs_30d)),
        "SettlementsCount7d": float(len(recs_7d)),
    }
    return "\n".join(lines), metrics


# --- FIX-EMOS-4: training-sample freshness emit -----------------------------
#
# Self-contained so FIX-EMOS-7 can land an analogous coefficient-observability
# block without merge conflicts. Returns the per-station-target snapshot for
# logging and for the handler's response payload. Never raises out of the
# main handler — the alarm machinery treats absent data as breaching, so a
# single bad invocation surfaces via the alarm rather than a 500 response.

_FILENAME_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def _list_all_objects(bucket, prefix):
    """Paginated list — returns ``[{Key, LastModified}, ...]``."""
    out = []
    kwargs = {"Bucket": bucket, "Prefix": prefix}
    while True:
        resp = _s3.list_objects_v2(**kwargs)
        out.extend(resp.get("Contents", []) or [])
        if resp.get("IsTruncated"):
            kwargs["ContinuationToken"] = resp["NextContinuationToken"]
        else:
            break
    return out


def _emit_freshness_metrics(now=None):
    """Emit ``TrainingSampleAge`` + ``StationTrainingN`` per (Station, Target).

    Returns a list of dict snapshots, one per pair.
    """
    if now is None:
        now = dt.datetime.now(dt.timezone.utc)
    today_utc = now.date()
    cutoff_filename = (today_utc - dt.timedelta(days=TRAINING_N_WINDOW_DAYS)).isoformat()

    snapshots = []
    metric_data = []
    for station in TRAINING_STATIONS:
        for target in TRAINING_TARGETS:
            prefix = f"{TRAINING_SAMPLES_PREFIX}/{station}/{target}/"
            try:
                contents = _list_all_objects(S3_BUCKET, prefix)
            except Exception as exc:  # pragma: no cover (smoke-tested live)
                LOG.exception("List failed for %s: %s", prefix, exc)
                contents = []

            if not contents:
                snapshots.append({
                    "station": station,
                    "target": target,
                    "n_total": 0,
                    "n_30d": 0,
                    "latest_modified": None,
                    "age_days": None,
                })
                continue

            latest_lm = max(c["LastModified"] for c in contents)
            if latest_lm.tzinfo is None:
                latest_lm = latest_lm.replace(tzinfo=dt.timezone.utc)
            age_days = (now - latest_lm).total_seconds() / 86400.0

            n_30d = 0
            today_str = today_utc.isoformat()
            for c in contents:
                key = c["Key"]
                base = key.rsplit("/", 1)[-1]
                m = _FILENAME_DATE_RE.match(base)
                if not m:
                    continue
                if m.group(1) >= cutoff_filename and m.group(1) <= today_str:
                    n_30d += 1

            snapshots.append({
                "station": station,
                "target": target,
                "n_total": len(contents),
                "n_30d": n_30d,
                "latest_modified": latest_lm.isoformat(),
                "age_days": round(age_days, 4),
            })

            dims = [
                {"Name": "Station", "Value": station},
                {"Name": "Target", "Value": target},
            ]
            metric_data.append({
                "MetricName": "TrainingSampleAge",
                "Dimensions": dims,
                "Timestamp": now,
                "Value": float(age_days),
                "Unit": "None",  # CW has no "Days" — unitless float.
            })
            metric_data.append({
                "MetricName": "StationTrainingN",
                "Dimensions": dims,
                "Timestamp": now,
                "Value": float(n_30d),
                "Unit": "Count",
            })

    # Batch — CW caps PutMetricData at 1000 entries / ~1 MB per call.
    for i in range(0, len(metric_data), 20):
        _cw.put_metric_data(
            Namespace=METRIC_NAMESPACE,
            MetricData=metric_data[i : i + 20],
        )
    LOG.info(
        "FIX-EMOS-4 emitted freshness metrics for %d station-targets",
        len(snapshots),
    )
    return snapshots


def _put_metrics(metrics):
    payload = []
    ts = dt.datetime.now(dt.timezone.utc)
    for name, value in metrics.items():
        if value is None:
            continue
        unit = "Count" if name.startswith("SettlementsCount") else "None"
        payload.append({
            "MetricName": name,
            "Timestamp": ts,
            "Value": float(value),
            "Unit": unit,
        })
    # Single namespace, batch up to 1000
    for i in range(0, len(payload), 20):
        _cw.put_metric_data(Namespace=METRIC_NAMESPACE, MetricData=payload[i:i+20])


def lambda_handler(event, context):
    LOG.info("Starting calibration audit")
    api_key = _get_secret(SECRET_API_KEY).strip()
    pem_str = _get_secret(SECRET_PEM)
    pem_bytes = pem_str.encode() if isinstance(pem_str, str) else pem_str
    # Defensive: never log key material
    del pem_str

    signed_get = _signer(pem_bytes, api_key)
    settlements = _fetch_all_settlements(signed_get)
    LOG.info("Pulled %d settlements", len(settlements))

    records = _build_records(settlements)
    now = dt.datetime.now(dt.timezone.utc)
    recs_30d = _filter_recent(records, 30, now)
    recs_7d = _filter_recent(records, 7, now)

    by_side_30d = {"yes": [r for r in recs_30d if r["side"] == "yes"],
                   "no":  [r for r in recs_30d if r["side"] == "no"]}

    report_md, metrics = _format_report(
        now, len(settlements), len(recs_30d), len(recs_7d), recs_30d, recs_7d, by_side_30d
    )
    LOG.info(
        "Metrics: Brier30d=%.4f ECE30d=%.4f LogLoss30d=%.4f BSS30d=%s MaxGap7d=%.4f n30=%d n7=%d",
        metrics["Brier30d"] if metrics["Brier30d"] is not None else float("nan"),
        metrics["ECE30d"] if metrics["ECE30d"] is not None else float("nan"),
        metrics["LogLoss30d"] if metrics["LogLoss30d"] is not None else float("nan"),
        f"{metrics['BSS30d']:.4f}" if metrics["BSS30d"] is not None else "n/a",
        metrics["MaxBandGapAbs7d"],
        len(recs_30d), len(recs_7d),
    )

    _put_metrics(metrics)

    # FIX-EMOS-4: emit per-station-target freshness metrics. Best-effort
    # — failures are logged but do not break the calibration audit.
    try:
        freshness_snapshots = _emit_freshness_metrics(now=now)
    except Exception:
        LOG.exception("FIX-EMOS-4 freshness metric emit failed; continuing")
        freshness_snapshots = []

    key = f"{S3_PREFIX}/{now.strftime('%Y%m%d')}.md"
    _s3.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=report_md.encode("utf-8"),
        ContentType="text/markdown; charset=utf-8",
    )
    s3_uri = f"s3://{S3_BUCKET}/{key}"
    LOG.info("Wrote audit to %s", s3_uri)

    alerted = False
    if (metrics["MaxBandGapAbs7d"] is not None and metrics["MaxBandGapAbs7d"] > ALERT_BAND_GAP_7D
            and len(recs_7d) >= ALERT_MIN_N_7D):
        subject = f"[KB4] Calibration drift detected — 7d band gap {metrics['MaxBandGapAbs7d']:.3f}"
        _sns.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=subject[:99],  # SNS subject max 100 chars
            Message=report_md[:250000],
        )
        alerted = True
        LOG.info("Published SNS alert: %s", subject)

    return {
        "statusCode": 200,
        "settlements_total": len(settlements),
        "n_30d": len(recs_30d),
        "n_7d": len(recs_7d),
        "metrics": {k: (round(v, 6) if v is not None else None) for k, v in metrics.items()},
        "s3_uri": s3_uri,
        "alerted": alerted,
        # FIX-EMOS-4: surface freshness snapshot for log replay / on-demand
        # invocations. CW metrics + alarms remain the durable channel.
        "freshness": freshness_snapshots,
    }
