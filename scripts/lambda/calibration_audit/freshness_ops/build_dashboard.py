"""Build kb4-emos-calibration dashboard. Saved to workspace + put to CW."""
import boto3, json

REGION = "us-east-1"
ACCOUNT = "569016464204"
NS = "KB4/Calibration"

cw = boto3.client("cloudwatch", region_name=REGION)

# Use SEARCH expression in widgets — CW dashboards support SEARCH (only alarms don't).
# Each widget is 24 wide / per row. Use 2 large widgets stacked + a markdown footer.

dashboard = {
    "widgets": [
        # Header markdown — always row 0, full width
        {
            "type": "text",
            "x": 0, "y": 0, "width": 24, "height": 2,
            "properties": {
                "markdown": (
                    "## KB4 EMOS Calibration Dashboard\n"
                    "Owner: FIX-EMOS-4 (training-sample freshness) \u2014 FIX-EMOS-7 will append "
                    "coefficient observability widgets to this dashboard.\n\n"
                    "**Source Lambda:** `kb4-calibration-audit` (nightly, cron `30 6 * * ? *` UTC). "
                    "**Namespace:** `KB4/Calibration`. **SNS:** "
                    "[`kb4-alerts`](https://us-east-1.console.aws.amazon.com/sns/v3/home?region=us-east-1#/topic/arn:aws:sns:us-east-1:569016464204:kb4-alerts)."
                )
            }
        },
        # Widget 1: TrainingSampleAge \u2014 line chart across all 30 station-targets
        {
            "type": "metric",
            "x": 0, "y": 2, "width": 24, "height": 8,
            "properties": {
                "title": "TrainingSampleAge (days) \u2014 per (Station, Target). Threshold = 2 days; alarm fires after 2 consecutive daily datapoints > 2.",
                "view": "timeSeries",
                "stacked": False,
                "region": REGION,
                "metrics": [
                    [
                        {
                            "expression": (
                                "SEARCH('{KB4/Calibration,Station,Target} "
                                "MetricName=\"TrainingSampleAge\"', 'Maximum', 86400)"
                            ),
                            "label": "TrainingSampleAge ($${PROP('Dim.Station')}/$${PROP('Dim.Target')})",
                            "id": "e1"
                        }
                    ]
                ],
                "yAxis": {"left": {"min": 0, "label": "days"}},
                "annotations": {
                    "horizontal": [
                        {
                            "label": "Stale threshold (2 days)",
                            "value": 2.0,
                            "color": "#d62728"
                        }
                    ]
                },
                "period": 86400,
                "stat": "Maximum",
                "liveData": True
            }
        },
        # Widget 2: StationTrainingN \u2014 line chart across all 30 station-targets
        {
            "type": "metric",
            "x": 0, "y": 10, "width": 24, "height": 8,
            "properties": {
                "title": "StationTrainingN (rolling 30d window count) \u2014 per (Station, Target). Floor = 30; alarm fires after 7 consecutive daily datapoints < 30.",
                "view": "timeSeries",
                "stacked": False,
                "region": REGION,
                "metrics": [
                    [
                        {
                            "expression": (
                                "SEARCH('{KB4/Calibration,Station,Target} "
                                "MetricName=\"StationTrainingN\"', 'Maximum', 86400)"
                            ),
                            "label": "StationTrainingN ($${PROP('Dim.Station')}/$${PROP('Dim.Target')})",
                            "id": "e2"
                        }
                    ]
                ],
                "yAxis": {"left": {"min": 0, "label": "files"}},
                "annotations": {
                    "horizontal": [
                        {
                            "label": "Training-N floor (30)",
                            "value": 30.0,
                            "color": "#d62728"
                        }
                    ]
                },
                "period": 86400,
                "stat": "Maximum",
                "liveData": True
            }
        },
        # Widget 3: Alarm state summary (markdown). Composites + counts.
        {
            "type": "alarm",
            "x": 0, "y": 18, "width": 12, "height": 4,
            "properties": {
                "title": "FIX-EMOS-4 composite alarms (state)",
                "alarms": [
                    f"arn:aws:cloudwatch:{REGION}:{ACCOUNT}:alarm:kb4-training-sample-stale",
                    f"arn:aws:cloudwatch:{REGION}:{ACCOUNT}:alarm:kb4-training-n-below-floor"
                ]
            }
        },
        {
            "type": "text",
            "x": 12, "y": 18, "width": 12, "height": 4,
            "properties": {
                "markdown": (
                    "### Alarm runbook\n"
                    "* **kb4-training-sample-stale** \u2014 a (Station, Target) "
                    "training-sample prefix has not received a new file for >2 days. "
                    "Inspect: `aws s3 ls s3://kalshibot4-staging/training_samples/{Station}/{Target}/ | tail`. "
                    "Likely cause: ingestion EC2 wedged.\n"
                    "* **kb4-training-n-below-floor** \u2014 rolling-30-day file count "
                    "fell below 30 for >7 days. EMOS refit Lambda will skip that pair "
                    "(FIX-EMOS-2 floor). Inspect ingestion gaps; trigger backfill if needed.\n\n"
                    "Both alarms publish to "
                    "[`kb4-alerts`](https://us-east-1.console.aws.amazon.com/sns/v3/home?region=us-east-1#/topic/arn:aws:sns:us-east-1:569016464204:kb4-alerts)."
                )
            }
        },
        # Reserved future-widget placeholder for FIX-EMOS-7. Two widgets to be
        # added at y=22 (StationCoefBoundPegged) and y=30 (StationCoefAge).
        # Leave empty for now \u2014 FIX-EMOS-7 will populate.
    ]
}

# Save
with open("/home/user/workspace/kb4_emos_fix4_dashboard.json","w") as fh:
    json.dump(dashboard, fh, indent=2)

# Push
resp = cw.put_dashboard(
    DashboardName="kb4-emos-calibration",
    DashboardBody=json.dumps(dashboard),
)
print("put_dashboard response:", resp.get("DashboardValidationMessages") or "OK")

dl = cw.describe_dashboards(DashboardNamePrefix="kb4-emos-calibration")
for d in dl.get("DashboardEntries",[]):
    print(f"DASHBOARD {d['DashboardName']:<25} arn={d['DashboardArn']}")
