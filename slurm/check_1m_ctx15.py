"""Is every 1M context-15 setting tuned? (user, Nov 24, 1:15 AM PST: "Add a reminder to confirm after 1M context 15 is
done.") Reads the progress grids of the tuning page that the page loop rewrites every 2 minutes.
  python3 slurm/check_1m_ctx15.py     prints the count and the settings still open; exit status 0 when all 30 are tuned (24 before iGDNTE and iGDNcTE were added on Nov 25),
                                      1 when some are open, 2 when the page is missing or more than 30 minutes old."""
import re
import sys
import time
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "results" / "final_lr_live.artifact.html"


def main():
    if not PAGE.exists() or time.time() - PAGE.stat().st_mtime > 1800:
        print("tuning page missing or stale: is slurm/final_lr_live.py --loop running?")
        return 2
    page = PAGE.read_text()
    tuned, still = 0, []
    for dataset, section in re.findall(r'<section data-dataset="(\w+)">(.*?)</section>', page, re.S):
        grid = re.search(r'<table class="pgrid">.*?</table>', section, re.S).group(0)
        for first, rest in re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', grid, re.S):
            cells = [re.sub(r"<.*?>", "", td) for td in re.findall(r"<td[^>]*>(.*?)</td>", rest, re.S)]
            text = cells[2]  # Columns: context 15 at 10K, 100K, 1M, 10M; then context 30.
            if text.startswith("✓"):
                tuned += 1
            else:
                still.append(f"{dataset} {re.sub(r'<.*?>', '', first, flags=re.S)} ({text})")
    stamp = re.search(r'class="stamp">([^<]*)', page).group(1)
    print(f"1M context 15: {tuned} of {tuned + len(still)} settings tuned (page of {stamp})")
    for item in still:
        print("   open:", item)
    # 30 since Nov 25: iGDNTE and iGDNcTE joined the experiments (10 models x 3 datasets).
    return 0 if not still and tuned == 30 else 1


if __name__ == "__main__":
    sys.exit(main())
