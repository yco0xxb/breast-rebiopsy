from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .archive import convert_archive
from .clinical_intake import compare_published_counts, import_lesions
from .cohort import Cohort, hospital_folds
from .contracts import atomic_json, rows
from .examination import read_planes, select_exam
from .experiments import factorial_contrast, run_adaptation, structured_experiment
from .locked_scores import assemble_scores, structured_transport
from .parallel import training_group
from .published import published_audit
from .readers import ReaderStudy, Reading
from .retrospective import AnalysisSet, analyse, baseline_table
from .screening import ScreeningCatalogue, screening_report
from .transport import evaluate_transport
from .tuning import select_candidates
from .window import read_window, window_report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Training and retrospective analysis of pathologic upgrade")
    commands = result.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True)
    dataset = argparse.ArgumentParser(add_help=False, parents=[common])
    dataset.add_argument("--study", type=Path, required=True)
    fitting = argparse.ArgumentParser(add_help=False, parents=[dataset])
    fitting.add_argument("--design", type=Path, default=Path("adaptation.yaml"))
    fitting.add_argument("--set", dest="overrides", action="append", default=[])
    adapt = commands.add_parser("adapt", parents=[fitting])
    adapt.add_argument("--variant", default="reference")
    adapt.add_argument("--encoder", type=Path, required=True)
    adapt.add_argument("--sha256", required=True)
    adapt.add_argument("--device", default="cpu")
    adapt.add_argument("--resume", action="store_true")
    transport = commands.add_parser("transport", parents=[fitting])
    transport.add_argument("--selection", type=Path, required=True)
    transport.add_argument("--encoder", type=Path, required=True)
    transport.add_argument("--sha256", required=True)
    transport.add_argument("--variant", default="reference")
    transport.add_argument("--device", default="cpu")
    transport.add_argument("--bootstrap", type=int, default=2000)
    compare = commands.add_parser("assemble", parents=[dataset])
    compare.add_argument("--index", type=Path, required=True)
    compare.add_argument("--partition", choices=("external", "temporal"), required=True)
    search = commands.add_parser("choose", parents=[common])
    search.add_argument("--candidates", type=Path, required=True)
    structured_hold = commands.add_parser("structured-transport", parents=[fitting])
    structured_hold.add_argument("--selection", type=Path, required=True)
    clinical = commands.add_parser("structured", parents=[fitting])
    clinical.add_argument("--arm", choices=("category", "clinical", "descriptors"), required=True)
    clinical.add_argument("--strength", type=float, default=1.0)
    imported = commands.add_parser("prepare-exams", parents=[common])
    imported.add_argument("--catalogue", type=Path, required=True)
    csaw = commands.add_parser("csaw-screening", parents=[common])
    csaw.add_argument("--table", type=Path, required=True)
    embed = commands.add_parser("embed-screening", parents=[common])
    embed.add_argument("--metadata", type=Path, required=True)
    embed.add_argument("--clinical", type=Path, required=True)
    for command in (csaw, embed):
        command.add_argument("--image-root", type=Path)
        command.add_argument("--read-images", type=int, default=0)
    intake = commands.add_parser("prepare-lesions", parents=[common])
    intake.add_argument("--records", type=Path, required=True)
    intake.add_argument("--mapping", type=Path, required=True)
    cohort = commands.add_parser("cohort", parents=[dataset])
    cohort.add_argument("--folds", type=int)
    cohort.add_argument("--published-counts", type=Path)
    cohort.add_argument("--records-only", action="store_true")
    retrospective = commands.add_parser("tables", parents=[dataset])
    retrospective.add_argument("--scores", type=Path, required=True)
    retrospective.add_argument("--partition", choices=("development", "external", "temporal"), required=True)
    readers = commands.add_parser("readers", parents=[common])
    readers.add_argument("--readings", type=Path, required=True)
    for command in (readers, retrospective):
        command.add_argument("--bootstrap", type=int, default=2000)
        command.add_argument("--seed", type=int, default=17)
    window = commands.add_parser("window-summary", parents=[common])
    window.add_argument("--log", type=Path, required=True)
    window.add_argument("--reference", type=Path, required=True)
    arithmetic = commands.add_parser("published-cells", parents=[common])
    arithmetic.add_argument("--cells", type=Path, default=Path("published_cells.json"))
    chart = commands.add_parser("figure", parents=[common])
    chart.add_argument("--report", type=Path, required=True)
    chart.add_argument("--kind", choices=("cohort", "external", "months"), required=True)
    effects = commands.add_parser("interaction", parents=[common])
    effects.add_argument("--runs", type=Path, required=True)
    effects.add_argument("--component", choices=("stratum", "experts"), required=True)
    return result


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "prepare-lesions":
        import_lesions(args.records, args.mapping, args.output)
        return
    if args.command in {"csaw-screening", "embed-screening"}:
        inputs = [args.table] if args.command == "csaw-screening" else [args.metadata, args.clinical]
        if args.output.resolve() in {file.resolve() for file in inputs}:
            raise ValueError("write the screening summary separately from its input tables")
        catalogue = (
            ScreeningCatalogue.csaw(args.table)
            if args.command == "csaw-screening"
            else ScreeningCatalogue.embed(args.metadata, args.clinical)
        )
        atomic_json(args.output, screening_report(catalogue, args.image_root, args.read_images))
        return
    if args.command == "figure":
        from .figures import render

        render(args.report, args.kind, args.output)
        return
    if args.command == "adapt":
        with training_group(args.device) as group:
            run_adaptation(
                args.study,
                args.design,
                args.overrides,
                args.variant,
                args.encoder,
                args.sha256,
                args.output,
                group,
                args.resume,
            )
        return
    if args.command == "transport":
        evaluate_transport(
            args.study,
            args.design,
            args.overrides,
            args.variant,
            args.selection,
            args.encoder,
            args.sha256,
            torch.device(args.device),
            args.bootstrap,
            args.output,
        )
        return
    if args.command == "assemble":
        assemble_scores(args.study, args.partition, args.index, args.output)
        return
    if args.command == "choose":
        atomic_json(args.output, select_candidates(args.candidates))
        return
    if args.command == "structured-transport":
        structured_transport(args.study, args.design, args.overrides, args.selection, args.output)
        return
    if args.command == "structured":
        structured_experiment(args.study, args.design, args.overrides, args.arm, args.output, args.strength)
        return
    report: dict[str, object]
    if args.command == "cohort":
        cohort = Cohort.read(args.study / "lesions.csv")
        report = baseline_table(cohort)
        if not args.records_only:
            planes = read_planes(args.study)
            report["included_planes"] = sum(
                len(select_exam(item, planes.get(item.lesion, ()))) for item in cohort.lesions
            )
        if args.published_counts:
            report["published_count_comparison"] = compare_published_counts(cohort, args.published_counts)
        if args.folds:
            folds = hospital_folds(cohort.subset("development"), args.folds)
            report["validation_hospitals"] = [sorted({x.site for x in fold.validation}) for fold in folds]
    elif args.command == "tables":
        subset = AnalysisSet.read(Cohort.read(args.study / "lesions.csv"), args.partition, args.scores)
        report = analyse(subset, args.bootstrap, args.seed)
    elif args.command == "readers":
        report = ReaderStudy(Reading.read(args.readings)).report(args.bootstrap, args.seed)
    elif args.command == "window-summary":
        reference = [float(row["risk"]) for row in rows(args.reference, ("risk",))]
        report = window_report(read_window(args.log), reference)
    elif args.command == "published-cells":
        report = published_audit(args.cells)
    elif args.command == "prepare-exams":
        convert_archive(args.catalogue, args.output)
        return
    else:
        single, double = {
            "stratum": ("no_stratum", "no_stratum_no_randomisation"),
            "experts": ("single_adapter", "single_no_randomisation"),
        }[args.component]
        report = factorial_contrast(args.runs, single, double)
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
