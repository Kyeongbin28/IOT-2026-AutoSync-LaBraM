"""Redraw published aggregate figures offline; no patient scores, EEG, model or GPU."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import report_tuab_replacement_paper as report


def rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def load_aggregates(root):
    summaries=rows(root/"full-split-summary.csv")
    resources=rows(root/"resource-summary.csv")
    contrasts=rows(root/"temporal-method-contrasts.csv")
    by_source=rows(root/"full-split-per-source.csv")
    for row in summaries:
        for key in list(row):
            if key.endswith(("_mean","_SD")):row[key]=float(row[key])
    for row in resources:
        row["batch_size"]=int(row["batch_size"])
        for key in list(row):
            if key.endswith(("_mean_of_medians","_SD_of_medians")):row[key]=float(row[key])
    for row in contrasts:
        for key in ("temporal_minus_comparator_mean","patient_cluster_CI95_low","patient_cluster_CI95_high"):
            row[key]=float(row[key])
    metrics={split:{} for split in report.SPLITS}
    for row in by_source:
        metrics[row["split"]][(int(row["source_parent_seed"]),row["mode"])]=dict(balanced_accuracy=float(row["balanced_accuracy"]))
    report.require(all({(int(r["source_parent_seed"]),r["mode"]) for r in by_source if r["split"]==s}=={(i,m) for i in report.SEEDS for m in report.MODES} for s in report.SPLITS),"All six methods and three source parents are required")
    return dict(summaries=summaries,resource_summaries=resources,contrasts=contrasts,metrics=metrics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--outputdir",type=Path,required=True)
    args=parser.parse_args()
    report.require(not args.outputdir.exists(),"Choose a fresh output directory")
    data=load_aggregates(args.results)
    args.outputdir.mkdir(parents=True)
    report.draw_quality_pareto(data,args.outputdir)
    report.draw_primary_contrast(data,args.outputdir)
    print("Replotted the published aggregate CSVs only. This does not replay patient-level metrics or retrain any model.")


if __name__=="__main__":main()
