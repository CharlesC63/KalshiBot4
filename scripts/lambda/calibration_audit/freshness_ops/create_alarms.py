"""Create per-pair simple alarms (no actions) + 2 composite alarms (with SNS actions)."""
import boto3, json

REGION = "us-east-1"
SNS = "arn:aws:sns:us-east-1:569016464204:kb4-alerts"
NS = "KB4/Calibration"
STATIONS = ["KATL","KBOS","KDCA","KDEN","KDFW","KHOU","KLAS","KLAX","KMDW","KMIA","KMSP","KNYC","KPHX","KSEA","KSFO"]
TARGETS = ["max","min"]

cw = boto3.client("cloudwatch", region_name=REGION)

simple_age_names = []
simple_n_names = []

# Lambda runs nightly at cron(30 6 * * ? *) — one data point per day per
# (Station,Target). Both alarms therefore use Period=86400 (one CW datapoint
# per day).
#
# P0.7: TreatMissingData is now "breaching" (was "missing"). A missing
# datapoint means the nightly calibration-audit Lambda did not emit for that
# (Station,Target) — i.e. the Lambda failed or the corpus vanished — which is
# exactly the "stranded calibration that paged nobody" failure mode. Missing
# data must therefore page, not be silently ignored. The EvaluationPeriods/
# DatapointsToAlarm windows below still require a SUSTAINED breach (so a single
# transient miss does not flap), but absence now counts toward that breach.
#
#   * TrainingSampleAge ("> 2 days for >24h")  -> 2 daily datapoints > 2.0
#     (a missing daily datapoint counts as breaching toward the 2-of-2 window).
#
#   * StationTrainingN  ("< 30 for >7 days")    -> 7 daily datapoints < 30.
#
# Underlying alarms have ActionsEnabled=False; SNS publishing happens on
# the composite parent.
for st in STATIONS:
    for tg in TARGETS:
        an = f"kb4-training-sample-stale-{st}-{tg}"
        cw.put_metric_alarm(
            AlarmName=an,
            AlarmDescription=(
                f"FIX-EMOS-4 underlying alarm: TrainingSampleAge for ({st},{tg}) "
                f"> 2 days for 2 consecutive daily datapoints (>24h sustained). "
                f"Composite parent: kb4-training-sample-stale."
            ),
            ComparisonOperator="GreaterThanThreshold",
            EvaluationPeriods=2,
            DatapointsToAlarm=2,
            Threshold=2.0,
            TreatMissingData="breaching",  # P0.7: missing nightly emit must page
            Namespace=NS,
            MetricName="TrainingSampleAge",
            Statistic="Maximum",
            Period=86400,
            Dimensions=[
                {"Name":"Station","Value":st},
                {"Name":"Target","Value":tg},
            ],
            ActionsEnabled=False,
        )
        simple_age_names.append(an)

        nn = f"kb4-training-n-below-floor-{st}-{tg}"
        cw.put_metric_alarm(
            AlarmName=nn,
            AlarmDescription=(
                f"FIX-EMOS-4 underlying alarm: StationTrainingN for ({st},{tg}) "
                f"< 30 for 7 consecutive daily datapoints (>7 days sustained). "
                f"Composite parent: kb4-training-n-below-floor."
            ),
            ComparisonOperator="LessThanThreshold",
            EvaluationPeriods=7,
            DatapointsToAlarm=7,
            Threshold=30.0,
            TreatMissingData="breaching",  # P0.7: missing nightly emit must page
            Namespace=NS,
            MetricName="StationTrainingN",
            Statistic="Maximum",
            Period=86400,
            Dimensions=[
                {"Name":"Station","Value":st},
                {"Name":"Target","Value":tg},
            ],
            ActionsEnabled=False,
        )
        simple_n_names.append(nn)

print(f"Created {len(simple_age_names)} age + {len(simple_n_names)} N simple alarms")

# Composite alarms — OR across all 30 pairs.
def or_rule(names):
    return " OR ".join([f'ALARM("{n}")' for n in names])

cw.put_composite_alarm(
    AlarmName="kb4-training-sample-stale",
    AlarmDescription=(
        "FIX-EMOS-4 composite alarm: any (Station,Target) TrainingSampleAge > 2 days "
        "for >24h. SNS: kb4-alerts. Source: kb4-calibration-audit Lambda. Underlying "
        f"alarms: kb4-training-sample-stale-* ({len(simple_age_names)} pairs)."
    ),
    AlarmRule=or_rule(simple_age_names),
    AlarmActions=[SNS],
    OKActions=[SNS],
    ActionsEnabled=True,
)

cw.put_composite_alarm(
    AlarmName="kb4-training-n-below-floor",
    AlarmDescription=(
        "FIX-EMOS-4 composite alarm: any (Station,Target) StationTrainingN < 30 for "
        ">7 days. SNS: kb4-alerts. Source: kb4-calibration-audit Lambda. Underlying "
        f"alarms: kb4-training-n-below-floor-* ({len(simple_n_names)} pairs)."
    ),
    AlarmRule=or_rule(simple_n_names),
    AlarmActions=[SNS],
    OKActions=[SNS],
    ActionsEnabled=True,
)

print("Composite alarms created.")

# Print summary
arns = cw.describe_alarms(
    AlarmNames=["kb4-training-sample-stale","kb4-training-n-below-floor"],
    AlarmTypes=["CompositeAlarm","MetricAlarm"],
)
for a in arns.get("CompositeAlarms",[]):
    print(f"COMPOSITE {a['AlarmName']:<35} state={a.get('StateValue','?'):<15} arn={a['AlarmArn']}")

with open("/home/user/workspace/kb4_emos_fix4_work/alarms_created.json","w") as fh:
    json.dump({
        "simple_age": simple_age_names,
        "simple_n": simple_n_names,
        "composite_age": "kb4-training-sample-stale",
        "composite_n": "kb4-training-n-below-floor",
    }, fh, indent=2)
print("Saved alarms_created.json")
