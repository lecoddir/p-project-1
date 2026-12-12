from __future__ import annotations

from pathlib import Path
import argparse
import asyncio
import json
import os

from .dataset_loader import approved_manifest, require


def isolated_environment(directory: Path):
    root=Path(directory).resolve()
    os.environ["LINKTOMAP_MODE"]="evaluation"
    os.environ["DATA_DIR"]=str(root/"test_data")
    os.environ["HF_HOME"]=str(root/"cache")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"


def parser():
    p=argparse.ArgumentParser(description="2-A synthetic replay / independent scorer; no final inference")
    sub=p.add_subparsers(dest="command",required=True)
    v=sub.add_parser("validate-dataset")
    v.add_argument("--dataset-dir",type=Path,required=True)
    v.add_argument("--dataset-kind",choices=("synthetic","final"),default="synthetic")
    v.add_argument("--zip",type=Path)
    r=sub.add_parser("run")
    r.add_argument("--engine",default="baseline_openai_replay")
    r.add_argument("--dataset-kind",choices=("synthetic",),required=True)
    r.add_argument("--input-dir",type=Path,required=True)
    r.add_argument("--output-dir",type=Path,required=True)
    r.add_argument("--offline",action="store_true")
    r.add_argument("--resume",action="store_true")
    r.add_argument("--session",action="append")
    d=sub.add_parser("proposed-replay", help="offline 3-A development inputs only")
    d.add_argument("--engine", required=True, choices=("ecp_v1","mhrp_v1","gasp_v1"))
    d.add_argument("--input-dir", type=Path, required=True)
    d.add_argument("--output-dir", type=Path, required=True)
    d.add_argument("--run-seconds", type=float, required=True)
    d.add_argument("--offline", action="store_true", required=True)
    d.add_argument("--resume", action="store_true")
    d.add_argument("--session", action="append")
    d.add_argument("--without")
    s=sub.add_parser("score")
    s.add_argument("--predictions",type=Path,required=True)
    s.add_argument("--gold-dir",type=Path,required=True)
    s.add_argument("--output",type=Path,required=True)
    l=sub.add_parser("smoke-live")
    l.add_argument("--dataset-kind",choices=("synthetic",),required=True)
    l.add_argument("--input-dir",type=Path,required=True)
    l.add_argument("--output-dir",type=Path,required=True)
    l.add_argument("--run-dir",type=Path,required=True)
    return p


async def live(args):
    # Validate the pin before importing a provider, touching credentials or doing GET.
    fixture=args.input_dir.resolve().parent
    approved_manifest(fixture)
    isolated_environment(args.run_dir)
    from .live_smoke import run_smoke
    return await run_smoke(fixture,args.output_dir,run_dir=args.run_dir)


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command=="validate-dataset":
            from .integrity import validate_dataset
            result=validate_dataset(args.dataset_dir,dataset_kind=args.dataset_kind,zip_path=args.zip)
        elif args.command=="run":
            require(args.offline,"run requires explicit --offline; use smoke-live for the bounded live flow")
            # Input/manifest checks happen before importing engine configuration.
            approved_manifest(args.input_dir.resolve().parent)
            isolated_environment(args.output_dir)
            from .runner import run_replay
            result=asyncio.run(run_replay(args.input_dir,args.output_dir,engine_id=args.engine,session_ids=args.session,resume=args.resume))
        elif args.command=="proposed-replay":
            isolated_environment(args.output_dir)
            from .runner import run_replay
            result=asyncio.run(run_replay(args.input_dir,args.output_dir,engine_id=args.engine,
                session_ids=args.session,resume=args.resume,mode="development",offline=True,
                run_timeout=args.run_seconds,engine_options={"without":args.without}))
        elif args.command=="score":
            from .report import score_predictions,save_report
            result=score_predictions(args.predictions,args.gold_dir)
            save_report(result,args.output)
        else:
            result=asyncio.run(live(args))
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if args.command=="smoke-live" and result.get("status")!="passed":
            return 2
        return 0
    except Exception as exc:
        # No raw requests, secrets, provider bodies or Q/A in CLI failure output.
        print(json.dumps({"status":"FAILED_VALIDATION","error_category":type(exc).__name__},ensure_ascii=False))
        return 2
