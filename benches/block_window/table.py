"""Prints the records of `block_window_two_gpus` in a directory as Markdown tables.

    python benches/block_window/table.py <directory of records>

Each timed row is one case in its own process. `against` names the row whose saved
latents the row's latents were compared with; `identical` means every byte is equal.
"""
import json
import sys
from pathlib import Path


# The order `matrix.sh` runs its rows in; other records follow by name.
ROWS = """probe reference aggregate streaming pipeline pipeline_host pipeline_small_first
pipeline_small_last moving moving_host refusal controls reference_hooks streaming_hooks
pipeline_hooks pipeline_hooks_host reference_cfg streaming_cfg pipeline_cfg pipeline_cfg_host
overlapped_cfg overlapped_cfg_host guidance_cfg guidance_cfg_roomy ring ring_roomy ring_fp8
ring_fp8_roomy""".split()


def place(label):
    return ROWS.index(label) if label in ROWS else len(ROWS)


def cards(record):
    parts = []
    for card in record.get("cards", []):
        window = card["window"]
        blocks = f"blocks {window[0]}..{window[1]}" if window else "all blocks"
        ring = f", ring {card['weight_ring_gib']:.2f}" if card["weight_ring_gib"] else ""
        parts.append(f"{blocks}: weights {card['weights_gib']:.2f}{ring}, peak {card['peak_gib']:.2f}")
    return "; ".join(parts)


def compared(value):
    if not value:
        return "-"
    close = value.get("closeness", value)
    if close["identical"]:
        return "identical"
    return f"max abs {close['max_abs_difference']:.3g}, cosine {close['cosine']:.7f}"


def limits(record):
    given = record.get("limits_gib") or []
    return " + ".join(f"{g:g}" for g in given) if given else "none"


def timed_row(label, record, timing, base):
    median = timing["median_sample_seconds"]
    ratio = f"{median / base:.2f}x" if base else "-"
    handoff = timing.get("handoff")
    copy = f"{handoff['milliseconds_per_copy']:.1f} ms x {handoff['copies_per_sample']}" if handoff else "-"
    against = record.get("against") or {}
    return (
        f"| {label} | {limits(record)} | {median:.3f} | {ratio} | {timing['first_sample_seconds']:.2f} | "
        f"{copy} | {compared(against)} ({against.get('reference', '-')}) | {cards(record)} |"
    )


def main():
    directory = Path(sys.argv[1])
    records = {}
    for path in sorted(directory.glob("*.json"), key=lambda p: (place(p.stem), p.stem)):
        records[path.stem] = json.loads(path.read_text())
    if not records:
        sys.exit(f"no records in {directory}")
    first = next(iter(records.values()))
    print(f"### {first['model']}, {first['steps']} steps\n")
    print("| case | limits GiB | median sample s | of its reference | first sample s | hand-over | output against | devices (GiB) |")
    print("|---|---|---|---|---|---|---|---|")
    notes = []
    for label, record in records.items():
        reference = (record.get("against") or {}).get("reference")
        base = None
        if reference in records and "timing" in records[reference]:
            base = records[reference]["timing"]["median_sample_seconds"]
        if "timing" in record:
            print(timed_row(label, record, record["timing"], base))
        if record["case"] == "moving":
            for phase in record["phases"]:
                name = f"{label}, cut at {phase['bounds'][1]} (set in {phase['set_windows_seconds']:.2f} s)"
                print(timed_row(name, {**record, "cards": phase["cards"]}, phase["timing"], base))
            notes.append(
                f"- `{label}`: moved cut against first {compared(record['moved_cut_against_first'])}; "
                f"moved back against first {compared(record['cut_moved_back_against_first'])}; "
                f"a cut that still fits is kept: {record['a_cut_that_fits_is_kept']}."
            )
        if record["case"] == "refusal":
            print(timed_row(f"{label}, after lifting the windows", record, record["timing_after_lifting_windows"], base))
            notes.append(
                f"- `{label}`: windows {record['forced_bounds']} gave `{record['pass_error']}` "
                f"(typed BlockWindowDoesNotFit: {record['pass_error_is_block_window_does_not_fit']}); "
                f"the rooms {record['room_gib']} GiB would have cut at {record['split_for_these_rooms']}."
            )
        if record["case"] == "controls":
            notes.append(
                f"- `{label}`: window on a model with a control: `{record['window_on_a_model_with_a_control']}`; "
                f"forward over a window with a control: `{record['forward_over_a_window_with_a_control']}`."
            )
        if record["case"] == "probe":
            blocks = record["blocks"]
            notes.append(
                f"- `{label}`: {blocks['count']} blocks, {blocks['total_gib']} GiB whole, largest {blocks['largest_gib']} GiB; "
                f"{record['beside_blocks_at_peak_gib']} GiB beside the blocks at the device's peak."
            )
        if record.get("one_host_copy") is False:
            notes.append(f"- `{label}`: the devices did NOT share one host copy.")
    failed = sorted(p.stem for p in directory.glob("*.stderr") if p.stem not in records)
    for label in failed:
        last = (directory / f"{label}.stderr").read_text().strip().splitlines()[-1:]
        notes.append(f"- `{label}`: failed: `{' '.join(last)}`")
    two = [r for r in records.values() if "one_host_copy" in r]
    if two and all(r["one_host_copy"] for r in two):
        notes.append(f"- All {len(two)} two-device rows that report it read one host copy of the weights.")
    print()
    print("\n".join(notes))


if __name__ == "__main__":
    main()
