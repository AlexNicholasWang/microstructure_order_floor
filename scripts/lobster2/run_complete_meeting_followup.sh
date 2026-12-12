#!/usr/bin/env bash
# Complete the MSF rolling OFI research-meeting follow-up on lobster2.
# Private market-derived outputs are NEVER pushed to the public repository.
set -euo pipefail

cd "$HOME/ofi-research"
if [ -f "$HOME/ofi-env/bin/activate" ]; then
  source "$HOME/ofi-env/bin/activate"
fi
mkdir -p scripts/lobster2 logs

BASE="team_results_regular"
OFI="$BASE/ofi_per_depth_79stocks_5min_stacked.csv"
PRICES="$BASE/daily_prices_with_SPY_79stocks.csv"
OUT="$BASE/meeting_followup_79"
RAW="https://raw.githubusercontent.com/AlexNicholasWang/microstructure_order_floor/main/scripts/lobster2"
for f in rolling_spy_excess.py summarize_rolling_meeting.py; do
    curl --fail --location --silent --show-error "$RAW/$f" -o "scripts/lobster2/$f"
done

for p in "$OFI" "$PRICES"; do
  if [ ! -s "$p" ]; then
    echo "ERROR: Input missing: $p" >&2
    exit 1
  fi
done
python - <<'PY'
import numpy, pandas, matplotlib, sklearn
print("Python dependencies: OK")
PY

mkdir -p "$OUT"
for method in svd market autoencoder; do
  echo ""
  echo "=== METHOD: $method ==="
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python scripts/lobster2/rolling_spy_excess.py \
      --ofi "$OFI" \
      --prices "$PRICES" \
      --window 3 \
      --weights "1,0.8,0.5" \
      --rank 10 \
      --method "$method" \
      --top 5 \
      --output "$OUT/$method"
done

echo ""
echo "=== VERIFY THREE MATCHED RUNS AND BUILD MEETING FIGURES ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/lobster2/summarize_rolling_meeting.py \
    --svd "$OUT/svd" \
    --market "$OUT/market" \
    --autoencoder "$OUT/autoencoder" \
    --output "$OUT/meeting_figures"

echo ""
echo "=== PRIVATE REPORT ==="
cat "$OUT/meeting_figures/meeting_summary.md"

echo ""
echo "=== PRIVATE ARCHIVE ==="
tar -czf "$BASE/msf_rolling_79_private_handoff.tar.gz" \
  -C "$BASE" "meeting_followup_79"
ls -lh "$BASE/msf_rolling_79_private_handoff.tar.gz"

echo ""
echo "SUCCESS: All four meeting objectives evaluated on the 79-stock coverage subset."
echo "Private figures: $OUT/meeting_figures"
echo "Important: Gross close-entry markouts are not executable PnL; short sample."
