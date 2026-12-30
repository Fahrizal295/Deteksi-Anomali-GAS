"""Orchestrate an active SENSOR trial with the official collector."""
import argparse
import csv
import io
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlopen
from statistics import median

from src.anomaly_detector import IsolationForestDetector
from src.config import DEFAULT_CONFIG
from src.cycle_timing import read_cycle_timing
from src.experiment_logging import verify_trial_integrity
from src.gradual_characterization import characterize
from src.ground_truth import EVENT_FIELDS, label_trial, read_trial_manifest
from src.live_feed import read_sensor_feed
from src.provenance import sha256_file
from src.telegram_audit import AUDIT_DIR, AUDIT_FILE, finalize_notifications
from src.trial_stability import MAX_ATTEMPTS, STABLE_SAMPLES
from src.trial_safety import verify_s3_safety, snapshot_s3_safety
from src.trial_timeline import NS, TrialTimeline, observed_events, read_records, trial_profile

ROOT=Path.cwd()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage",type=Path)
parser.add_argument("--precheck-only",action="store_true")
parser.add_argument("--operator-ready",action="store_true")
parser.add_argument("--plan-only",action="store_true")
parser.add_argument("--final-approved",action="store_true")
parser.add_argument("--safety-record",type=Path,help="S3 trial-specific facility safety attestation and document hashes")
parser.add_argument("--observation-mode",choices=("controlled","passive-vehicle-cabin"),default="controlled")
parser.add_argument("--ventilation-ledger",type=Path,help="Optional actual ventilation observations, kept separate from ground truth")
parser.add_argument("--trial-id",default="pilot_s2_001")
parser.add_argument("--stimulus-start",type=int)
parser.add_argument("--recovery-start",type=int)
parser.add_argument("--reference-ledger",type=Path,help="Independent logger export in the official trial_events schema")
args=parser.parse_args()
STAGE=args.stage.resolve()
TRIAL_ID=args.trial_id
try:
    SCENARIO, ROLE, DURATION, PHASES=trial_profile(TRIAL_ID,args.stimulus_start,args.recovery_start,mode=args.observation_mode)
except ValueError as exc:
    parser.error(str(exc))
TRIAL=ROOT/"data/experiments"/TRIAL_ID
MODEL=ROOT/"data/models/isolation_forest_phase10_001.joblib"
HASH="4a02c937ab0c601f2e7cd7c277679902a4a84b05778e7b690d5f2882883d89e3"
FEED=Path("data/runtime/current_feed.csv")
ACQ="gas-acquisition.service"
DASH="gas-dashboard.service"
TG="gas-telegram.service"


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def command(*args):
    return subprocess.check_output(args,text=True,timeout=35).strip()


def unit(*args):
    return command("systemctl","--user",*args)


def pid(name):
    return unit("show",name,"-p","MainPID","--value")


def owner_check(child):
    require(set(command("fuser","/dev/serial0","/dev/i2c-1").split())=={str(child)},
            "Unexpected UART or I2C owner")


def status(state,**extra):
    tmp=STAGE/"status.tmp"
    tmp.write_text(json.dumps({"state":state,"timestamp_utc":datetime.now(timezone.utc).isoformat(),**extra},
                              indent=2)+"\n",encoding="utf-8")
    tmp.replace(STAGE/"status.json")


def point(target):
    tmp=FEED.with_name(f".s1-feed-{os.getpid()}")
    tmp.symlink_to(target)
    tmp.replace(FEED)


def stop_process(child, sig):
    if child is None or child.poll() is not None:
        return
    child.send_signal(sig)
    try:
        child.wait(timeout=35)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=7)
        raise RuntimeError("A pilot subprocess did not terminate gracefully")


def proc_env(process_id):
    return {os.fsdecode(k):os.fsdecode(v) for k,v in
            (part.split(b"=",1) for part in Path("/proc",process_id,"environ").read_bytes().split(bytes([0])) if b"=" in part)}


def initial_window(frame):
    """Check sensor continuity and raw thresholds independently of IF labels."""
    window=frame.tail(30)
    require(len(window)==30 and window["source"].eq("SENSOR").all(),"Missing 30 recent SENSOR rows")
    require(window[["valid","co_valid","co2_valid"]].eq(True).all().all(),
            "Initial window contains invalid sensor readings")
    intervals=window["timestamp"].diff().dropna().dt.total_seconds()
    require(bool(intervals.between(0,1.5,inclusive="right").all()),"Initial window contains a sampling gap")
    checks=(("co_ppm",DEFAULT_CONFIG.co_threshold_ppm),("co2_ppm",DEFAULT_CONFIG.co2_threshold_ppm))
    evidence={"samples":30,"interval_s":{"min":float(intervals.min()),"max":float(intervals.max())}}
    for gas,threshold in checks:
        data=window[gas].astype(float)
        require(bool((data.ge(0)&data.lt(threshold)).all()),f"Initial window reaches threshold or is invalid: {gas}")
        evidence[gas]={"min":float(data.min()),"max":float(data.max()),"median":median(data),
                       "first":float(data.iloc[0]),"last":float(data.iloc[-1]),
                       "max_adjacent_delta":float(data.diff().abs().max())}
    return evidence


def startup():
    require(not os.path.lexists(TRIAL),"Trial ID already exists")
    require(shutil.disk_usage(ROOT).free>10_000_000,"Insufficient storage for trial and audit files")
    require(FEED.readlink()==Path("live_sensor_readings.csv"),"Expected regular LIVE pointer")
    require(command("timedatectl","show","-p","NTPSynchronized","--value")=="yes", "NTP not synchronized")
    unit("is-active",ACQ,DASH,TG)
    pids={u:pid(u) for u in (ACQ,DASH,TG)}
    owner_check(pids[ACQ])
    require(sha256_file(MODEL)==HASH and
            IsolationForestDetector.load(MODEL).artifact_manifest["model_sha256"]==HASH,"Model digest or loader")
    frame=read_sensor_feed(FEED)
    latest=frame.iloc[-1]
    age=(datetime.now(timezone.utc)-latest["timestamp"]).total_seconds()
    require(0<=age<=8 and latest["source"]=="SENSOR" and latest["model_status"]=="READY"
            and bool(latest["co_valid"]) and bool(latest["co2_valid"]), "LIVE sensors or model not ready")
    previous_env=proc_env(pids[TG])
    require(bool(previous_env.get("TELEGRAM_BOT_TOKEN")) and bool(previous_env.get("TELEGRAM_CHAT_ID")),
            "Existing Telegram worker is missing runtime settings")
    try:
        with urlopen("https://api.telegram.org/bot"+previous_env["TELEGRAM_BOT_TOKEN"]+"/getMe",timeout=8) as response:
            bot=json.load(response)
        authenticated=bool(bot.get("ok") and bot.get("result",{}).get("is_bot"))
    except Exception:
        authenticated=False
    require(authenticated,"Telegram Bot API getMe failed")
    window=initial_window(frame) if TRIAL_ID=="pilot_s2_002" else {}
    return pids,previous_env,age,window


def restored():
    unit("is-active",ACQ,DASH,TG)
    end=time.monotonic()+45
    live=None
    while time.monotonic()<end:
        frame=read_sensor_feed(FEED)
        if not frame.empty:
            last=frame.iloc[-1]
            age=(datetime.now(timezone.utc)-last["timestamp"]).total_seconds()
            if 0<=age<=8 and last["model_status"]=="READY" and last["source"]=="SENSOR" and bool(last["feature_ready"]):
                live={"source":"SENSOR","age_s":age,"feature_ready":True,"model_status":"READY"}
                break
        time.sleep(1)
    require(live is not None,"Regular LIVE feed did not return to feature-ready SENSOR")
    with urlopen("http://127.0.0.1:8501/_stcore/health",timeout=5) as response:
        health=response.read().decode().strip()
    require(health=="ok","Dashboard endpoint unavailable after trial")
    pids={u:pid(u) for u in (ACQ,DASH,TG)}
    owner_check(pids[ACQ])
    return {**live,"pids":pids,"feed":str(FEED.readlink()),"dashboard_health":health,
            "sensor_owner":pids[ACQ]}


def broadcast(record):
    temp=STAGE/"progress.tmp"
    temp.write_text(json.dumps(record,ensure_ascii=False)+"\n",encoding="utf-8")
    temp.replace(STAGE/"progress.json")
    if record["type"] == "COUNTDOWN":
        print(f'Bersiap: countdown {record["remaining_s"]} s | {record["instruction"]}',flush=True)
    elif record["type"] == "SCHEDULE":
        print(f'FASE {record["phase"]} | t={record["elapsed_s"]:03d} s | {record["instruction"]}',flush=True)
    elif record["type"] == "PROGRESS":
        print(f'{record["phase"]} | elapsed {record["elapsed_s"]:03d}/{DURATION} s | sisa {record["remaining_s"]:03d} s',flush=True)
    elif record["type"] == "STABILIZATION":
        print(f'Stabilisasi | {record["instruction"]}',flush=True)
    else:
        print(f'Trial {record["outcome"]}',flush=True)


def stop_requested():
    require(not (STAGE/"STOP").exists(),"Emergency stop requested by operator")


def observe(collector, worker):
    timing=TRIAL/"cycle_timing.csv"
    until=time.monotonic()+5
    while time.monotonic()<until:
        stop_requested()
        clock_rows=read_records(timing)
        if clock_rows and clock_rows[0].get("scheduled_release_monotonic_ns"):
            break
        time.sleep(.05)
    else:
        raise RuntimeError("No first cycle release available")
    anchor=int(clock_rows[0]["scheduled_release_monotonic_ns"])
    before=time.monotonic_ns()
    utc=datetime.now(timezone.utc)
    mapping=((before+time.monotonic_ns())//2,utc)
    end=anchor+(DURATION+38)*NS
    with (STAGE/"scheduled_events.jsonl").open("x",encoding="utf-8") as journal:
        timeline=TrialTimeline(TRIAL_ID,anchor,mapping,DURATION,PHASES,journal,broadcast)
        try:
            while collector.poll() is None or time.monotonic_ns()<anchor+DURATION*NS:
                now=time.monotonic_ns()
                stop_requested()
                require(worker.poll() is None,"Telegram audit worker stopped while collecting")
                require(collector.poll() in (None,0),"Collector failed")
                require(now<end,"Collector did not complete within time budget")
                timeline.update(now)
                time.sleep(.10)
            timeline.update(time.monotonic_ns())
            timeline.finish("COMPLETED")
        except BaseException:
            timeline.finish("INTERRUPTED")
            raise


def final_annotations(manifest):
    if args.observation_mode=="passive-vehicle-cabin":
        ventilation_status="UNAVAILABLE"
        if args.ventilation_ledger is not None:
            payload=args.ventilation_ledger.read_bytes()
            records=list(csv.DictReader(payload.decode("utf-8-sig").splitlines()))
            require(records and all(r.get("trial_id")==TRIAL_ID and r.get("timestamp_utc") and r.get("observation") and
                                   r.get("source") in ("OPERATOR_REPORT","VEHICLE_LOG") for r in records),
                    "Ventilation observations require identity, timestamp, observation and source")
            with (TRIAL/"ventilation_observations.csv").open("xb") as f:
                f.write(payload)
            ventilation_status="SEPARATE_OBSERVATION_NOT_GROUND_TRUTH"
        with (TRIAL/"observation_protocol.json").open("x",encoding="utf-8") as f:
            json.dump({"trial_id":TRIAL_ID,"mode":args.observation_mode,"protocol_version":"passive-cabin-v1",
                       "scenario_id_scope":"RESERVATION_ONLY_NOT_OBSERVED_CONCENTRATION_PATTERN",
                       "assumed_concentration_trend":None,"intentional_gas_release":False,
                       "ventilation_observations":ventilation_status},f,indent=2)
    ledger=TRIAL/"trial_events.csv"
    reference={"reference_status":"UNAVAILABLE"}
    if args.reference_ledger and args.reference_ledger.is_file():
        payload=args.reference_ledger.read_bytes()
        records=list(csv.DictReader(payload.decode("utf-8-sig").splitlines(keepends=True)))
        require(records and all(tuple(row)==EVENT_FIELDS and row["trial_id"]==TRIAL_ID and
                                row["label_source"] in ("REFERENCE_NORMAL","REFERENCE_EVENT","REFERENCE_AMBIGUOUS")
                                for row in records),"Independent logger export has invalid identity or labels")
        candidate=ledger.with_suffix(".candidate")
        with candidate.open("xb") as f:
            f.write(payload)
        require(sha256_file(candidate)==sha256_file(args.reference_ledger),"Logger export changed during snapshot")
        reference={"reference_status":"INDEPENDENT_LOGGER","reference_sha256":sha256_file(candidate)}
        candidate.replace(ledger)
    label_trial(TRIAL)
    finalize_notifications(TRIAL)
    scheduled=[json.loads(line) for line in (STAGE/"scheduled_events.jsonl").read_text(encoding="utf-8").splitlines()]
    planned={r["event"]:r["scheduled_monotonic_ns"] for r in scheduled if r["type"]=="SCHEDULE"}
    observations,already_anomaly=observed_events(
        read_records(TRIAL/"samples.csv"),manifest["co_threshold_ppm"],manifest["co2_threshold_ppm"],
        planned.get("SCHEDULED_STIMULUS_START"),planned.get("SCHEDULED_STIMULUS_STOP"),
    )
    events={"trial_id":TRIAL_ID,"schedule":scheduled,"observations":observations,
            "last_pre_cue_valid_if_anomaly":already_anomaly,
            "telegram_api":[{k:r[k] for k in ("notification_id","dispatch_id","sample_index","outcome",
                            "request_start_timestamp_utc","response_timestamp_utc","device_receipt_status")}
                            for r in read_records(TRIAL/AUDIT_DIR/AUDIT_FILE) if r["record_type"]=="ATTEMPT"]}
    with (TRIAL/"automatic_events.json").open("x",encoding="utf-8") as f:
        json.dump(events,f,indent=2,ensure_ascii=False)
    if ROLE=="TESTING" and SCENARIO=="S2":
        profile=characterize(read_records(TRIAL/"samples.csv"),PHASES[1][0],PHASES[2][0])
        with (TRIAL/"scenario_characterization.json").open("x",encoding="utf-8") as f:
            json.dump(profile,f,indent=2,ensure_ascii=False,allow_nan=False)
    return reference


def main():
    if args.plan_only:
        print(json.dumps({"trial_id":TRIAL_ID,"scenario":SCENARIO,"role":ROLE,"duration_s":DURATION,
                          "sampling_interval_s":1,"phases":PHASES,
                          "observation_mode":args.observation_mode,
                          "safety_documentation_required":SCENARIO=="S3" and args.observation_mode=="controlled",
                          "operator_safety_record_required":SCENARIO=="S3" or args.observation_mode=="passive-vehicle-cabin",
                          "post_handoff_stability":({"consecutive_sensor_samples":STABLE_SAMPLES,
                             "max_attempts":MAX_ATTEMPTS,"audit_separate_from_trial":True} if ROLE=="TESTING" else None),
                          "acquisition_started":False}))
        return
    # Fail closed before service queries, sensor handoff or acquisition.
    passive=args.observation_mode=="passive-vehicle-cabin"
    safety_required=SCENARIO=="S3" or passive
    # Preparation may inspect LIVE without attesting operator readiness; execution always requires the record.
    safety=(verify_s3_safety(args.safety_record,TRIAL_ID,mode=args.observation_mode)
            if safety_required and not (args.precheck_only and passive and args.safety_record is None) else None)
    if args.precheck_only:
        pids,_,age,window=startup()
        print(json.dumps({"state":"PRECHECK_OK","sensor_owner":pids[ACQ],"model_sha256":HASH,
                          "sample_age_s":age,"telegram_getme_ok":True,"ntp_synchronized":True,"initial_window":window,
                          "operator_safety_verified":safety is not None,"observation_mode":args.observation_mode}))
        return
    require(args.operator_ready,"Operator confirmation is required before acquisition")
    require(ROLE!="TESTING" or args.final_approved,"Separate final testing approval is required")
    require(ROLE!="TESTING" or sys.stdout.isatty(),"Final testing requires a live terminal for operator cues")
    if safety is not None:
        snapshot_s3_safety(safety,STAGE)
    collector=worker=None
    stop_acq=stop_tg=False
    old=FEED.readlink()
    state_data={}
    try:
        status("PREFLIGHT")
        original,env,age,window=startup()
        state_data["preflight"]={"pids":original,"live_sample_age_s":age,"model_sha256":HASH,
                                 "ntp_synchronized":True,"telegram_getme_ok":True,
                                 "operator_ready_confirmed":True,"no_co_stimulus":passive or SCENARIO!="S3","initial_window":window,
                                 "observation_mode":args.observation_mode}
        if safety is not None:
            state_data["safety"]=safety
        for seconds in range(12,0,-1):
            stop_requested()
            broadcast({"type":"COUNTDOWN","remaining_s":seconds,"instruction":"Bersiap. Pertahankan kondisi normal."})
            time.sleep(1)
        stop_requested()
        if safety is not None:
            current=verify_s3_safety(args.safety_record,TRIAL_ID,mode=args.observation_mode)
            require(current==safety,"S3 safety record changed before handoff")
        status("HANDOFF",**state_data)
        stop_tg=True
        unit("stop",TG)
        require(pid(TG)=="0","Old Telegram worker did not stop")
        stop_acq=True
        unit("stop",ACQ)
        fuser=subprocess.run(("fuser","/dev/serial0","/dev/i2c-1"),capture_output=True)
        require(fuser.returncode==1 and not fuser.stdout and not fuser.stderr,"Sensors are still in use")
        with (STAGE/"collector.log").open("x") as collector_log,(STAGE/"telegram.log").open("x") as telegram_log:
            env["PYTHONDONTWRITEBYTECODE"]="1"
            collector_args=[sys.executable,"-u","-m","src.acquisition_service","--mode","sensor","--model",str(MODEL),
                 "--lock","data/acquisition_service.lock","--experiments-dir","data/experiments",
                 "--trial-id",TRIAL_ID,"--scenario-id",SCENARIO,"--dataset-role",ROLE,"--max-samples",str(DURATION)]
            audit_dir=STAGE/"stabilization"
            if ROLE=="TESTING":
                collector_args.extend(("--stabilization-dir",str(audit_dir)))
                status("STABILIZING",**state_data)
                broadcast({"type":"STABILIZATION","instruction":
                    "Pertahankan kondisi normal. Slot resmi belum dimulai."})
            # Staging modules must win over the production checkout while paths remain relative to ROOT.
            module_root=Path(__file__).resolve().parents[1]
            child_env={**os.environ,"PYTHONPATH":os.pathsep.join((str(module_root),str(ROOT)))}
            collector_args.insert(1,"-P")
            collector=subprocess.Popen(collector_args,stdout=collector_log,stderr=subprocess.STDOUT,
                                       start_new_session=True,env=child_env)
            sample=TRIAL/"samples.csv"
            end=time.monotonic()+30+(MAX_ATTEMPTS if ROLE=="TESTING" else 0)
            while time.monotonic()<end:
                stop_requested()
                require(collector.poll() is None,"Collector exited before creating samples")
                if sample.is_file() and len(sample.read_bytes().splitlines())>=2:
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("Collector did not reach official acquisition within pre-trial budget")
            owner_check(collector.pid)
            if ROLE=="TESTING":
                evidence=audit_dir/"stabilization_manifest.json"
                gate=json.loads(evidence.read_text(encoding="utf-8"))
                require(gate["status"]=="PASSED" and gate["trial_id"]==TRIAL_ID and
                        gate["samples_sha256"]==sha256_file(audit_dir/"stabilization_samples.csv"),
                        "Missing verified post-handoff stability audit")
                state_data["stabilization"]={"directory":str(audit_dir),"manifest_sha256":sha256_file(evidence),
                                             "samples_sha256":gate["samples_sha256"],"observations":gate["observations"]}
            require(pid(DASH)==original[DASH],"Dashboard restarted during acquisition handoff")
            point(sample)
            worker=subprocess.Popen(
                [sys.executable,"-u","-m","src.telegram_service","--audit-trial",str(TRIAL),
                 "--clock-sync","SYNCHRONIZED"],env=env,stdout=telegram_log,stderr=subprocess.STDOUT,
                start_new_session=True)
            status("COLLECTING",collector_pid=collector.pid,telegram_audit_pid=worker.pid,**state_data)
            observe(collector,worker)
            require(collector.returncode==0 and worker.poll() is None,"Collector or Telegram audit worker failed")
            # Let the final CSV snapshot be observed by the sole audited worker.
            time.sleep(2)
            stop_process(worker,signal.SIGTERM)
            require(worker.returncode==0,"Telegram worker did not close the audit ledger")
    except BaseException as exc:
        state_data["collection_error"]=f"{type(exc).__name__}: {exc}"
        state_data["operator_interrupted"]=isinstance(exc,KeyboardInterrupt) or (STAGE/"STOP").exists()
    finally:
        try:
            stop_process(worker,signal.SIGTERM)
        except BaseException as exc:
            state_data["telegram_stop_error"]=str(exc)
        try:
            stop_process(collector,signal.SIGINT)
        except BaseException as exc:
            state_data["collector_stop_error"]=str(exc)
        for name, action in (
            ("feed_restore",lambda:point(old) if stop_acq else None),
            ("acquisition_restore",lambda:unit("start",ACQ) if stop_acq else None),
            ("telegram_restore",lambda:unit("start",TG) if stop_tg else None),
            ("live_verification",lambda:state_data.update(restored=restored()) if stop_acq else None)):
            try:
                action()
            except BaseException as exc:
                state_data[name+"_error"]=str(exc)
        status("FINALIZING",**state_data)
    try:
        require(not any(k.endswith("_error") for k in state_data), "Review capture/restoration errors before sealing")
        manifest=read_trial_manifest(TRIAL)
        require((manifest["trial_status"],manifest["source"],manifest["dataset_role"],manifest["sample_count"],
                 manifest["model_status"],manifest["model_sha256"])==("COMPLETED","SENSOR",ROLE,DURATION,"READY",HASH),
                "Completed trial does not match approved identity")
        verify_trial_integrity(TRIAL,manifest)
        require(len(read_cycle_timing(TRIAL,manifest))==DURATION,"Incomplete cycle timing ledger")
        state_data.update(final_annotations(manifest))
        hashes={p.relative_to(TRIAL).as_posix():sha256_file(p) for p in sorted(TRIAL.rglob("*")) if p.is_file()}
        (STAGE/"trial.sha256").write_text("".join(f"{h}  {n}\n" for n,h in hashes.items()),encoding="ascii")
        state_data.update(trial_directory=str(TRIAL),files=len(hashes),sample_count=manifest["sample_count"],
                          model_sha256=manifest["model_sha256"])
        status("COMPLETE",**state_data)
    except BaseException as exc:
        if state_data.get("operator_interrupted") and TRIAL.is_dir():
            hashes={p.relative_to(TRIAL).as_posix():sha256_file(p) for p in sorted(TRIAL.rglob("*")) if p.is_file()}
            (STAGE/"trial.sha256").write_text("".join(f"{h}  {n}\n" for n,h in hashes.items()),encoding="ascii")
            status("INTERRUPTED",trial_directory=str(TRIAL),files=len(hashes),**state_data)
        else:
            status("FAILED",finalization_error=f"{type(exc).__name__}: {exc}",**state_data)
        raise


def interrupted(number,frame):
    raise KeyboardInterrupt(f"signal {number}")


for name in ("SIGINT","SIGTERM","SIGHUP"):
    sig=getattr(signal,name,None)
    if sig is not None:
        signal.signal(sig,interrupted)
main()
